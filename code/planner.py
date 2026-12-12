"""Deterministic planner: evidence -> allocation, metrics, comparisons, creative notes."""
import operator as op
import re
from collections import OrderedDict, defaultdict

OPS = {"<=": op.le, ">=": op.ge, "<": op.lt, ">": op.gt}


def num(x):
    if x is None:
        return None
    x = round(float(x), 2)
    return int(x) if x == int(x) else x


def mmss(ms):
    """mm:ss with decimal seconds when the boundary is not a whole second (e.g. 34610 -> 00:34.61), as in the reference plans."""
    ms = int(ms)
    s, frac = divmod(ms, 1000)
    return f"{s // 60:02d}:{s % 60:02d}" + ("." + f"{frac:03d}".rstrip("0") if frac else "")


def parse_ts(text):
    """All mm:ss[.fff] timestamps in text, as milliseconds."""
    return [(int(m) * 60 + int(s)) * 1000 + (int((f + "00")[:3]) if f else 0) for m, s, f in re.findall(r"(\d{1,2}):(\d\d)(?:\.(\d{1,3}))?", str(text))]


def parse_unit_values(question):
    """'$22 per qualifying unit for ad_09 and $25 for ad_11' -> {ad_09:22, ad_11:25}."""
    vals = {}
    for m in re.finditer(r"\$(\d+(?:\.\d+)?)\s*(?:per [a-z ]+? )?for (ad_\d+)", question):
        vals[m.group(2)] = float(m.group(1))
    for m in re.finditer(r"(ad_\d+)[^$.]{0,40}\$(\d+(?:\.\d+)?)", question):
        vals.setdefault(m.group(1), float(m.group(2)))
    return vals


def build_candidates(store, req, trace):
    cid, as_of = req["case_id"], req["as_of"]
    event, metric = req["success_event"], req["secondary_metric"]
    limit = float(req["secondary_limit_pct"])
    cmp_fn = OPS[req["secondary_operator"]]
    scopes = {s["scope_id"]: s for s in store.case_scopes(cid)}
    trace.append({"tool": "case_scopes", "case_id": cid, "n": len(scopes),
                  "eligible": [k for k, s in scopes.items() if s["eligible"] == 1]})
    dels = store.deliveries(list(scopes), as_of)
    trace.append({"tool": "deliveries", "as_of": as_of, "n": len(dels)})
    groups = OrderedDict()
    for d in dels:
        ad = store.ad(d["ad_id"])
        if not ad or ad["ad_source"] != "campaign" or ad["campaign_id"] != req["campaign_id"]:
            continue
        groups.setdefault((d["ad_id"], d["scope_id"]), []).append(d)
    cands = []
    for (ad_id, sid), ds in groups.items():
        c = {"ad_id": ad_id, "scope_id": sid, "scope": scopes[sid], "deliveries": [d["delivery_id"] for d in ds],
             "spend": sum(d["spend_usd"] for d in ds), "impressions": sum(d["impressions"] for d in ds),
             "clicks": sum(d["clicks"] for d in ds), "refs": [], "dates": sorted({d["delivery_date"] for d in ds})}
        outs, pend_o, sn, sd, pend_s, nosec = 0, False, 0, 0, False, False
        for d in ds:
            o = store.outcome(d["delivery_id"], event, as_of)
            if o is None:
                pend_o = True
            elif o["count"] is None:
                pend_o = True
                c["refs"].append((o["report_id"], f"{ad_id} outcome pending, settles {o['settles_on']}"))
            else:
                outs += o["count"]
                c["refs"].append((o["report_id"], f"{ad_id} {o['count']} qualifying outcomes in {scopes[sid]['region'] or scopes[sid]['country']}"))
            s = store.secondary(d["delivery_id"], metric, as_of)
            if s is None:
                nosec = True
            elif s["numerator"] is None:
                pend_s = True
                c["refs"].append((s["report_id"], f"{ad_id} {metric} pending, expected {s['settles_on']}"))
            else:
                sn += s["numerator"]; sd += s["denominator"]
                c["refs"].append((s["report_id"], f"{metric} was {s['numerator']} of {s['denominator']} over {s['window_days']} days"))
        c["outcomes"] = outs
        c["p_status"] = "pending" if pend_o else "confirmed"
        c["cpo"] = c["spend"] / outs if outs > 0 and not pend_o else None
        if pend_s:
            c.update(s_status="pending", s_val=None, meets=None)
        elif nosec or sd == 0:
            c.update(s_status="unavailable", s_val=None, meets=None)
        else:
            v = sn / sd * 100
            c.update(s_status="confirmed", s_val=v, meets=bool(cmp_fn(round(v, 2), limit)))
        c["sec_num"], c["sec_den"] = sn, sd
        lim = store.ad_limit(sid, ad_id, as_of)
        c["ad_limit"] = lim
        cands.append(c)
    trace.append({"tool": "candidates", "n": len(cands)})
    return cands


def allocate(req, cands, store, trace):
    budget = float(req["budget_usd"])
    obj = req["objective"]
    unit_vals = parse_unit_values(req["question"])
    base_val = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") else None
    inc = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") else 0.0

    def score(c):
        if obj == "net_value":
            v = unit_vals.get(c["ad_id"], base_val)
            if v is None:
                v = 0
            v -= inc
            return (v - c["cpo"]) / c["cpo"]  # net per $ spent
        return -c["cpo"]

    ok = [c for c in cands if c["scope"]["eligible"] == 1 and c["meets"] is True
          and c["cpo"] is not None]
    if obj == "net_value" and "full-budget alternatives" in req["question"]:
        return allocate_reservation(req, ok, budget, inc, trace)
    if obj == "net_value":
        ok = [c for c in ok if score(c) > 0]
    ok.sort(key=lambda c: (-score(c), c["ad_id"]))
    scope_used = defaultdict(float)
    alloc, remaining = [], budget
    for c in ok:
        if remaining <= 0:
            break
        cap = c["scope"]["max_spend_usd"]
        room = remaining
        if cap is not None:
            room = min(room, cap - scope_used[c["scope_id"]])
        lim = c["ad_limit"]
        if lim is not None and lim["max_spend_usd"] is not None:
            room = min(room, lim["max_spend_usd"])
            c["refs"].append((lim["limit_id"], f"{c['ad_id']} in {c['scope_id']} capped at ${num(lim['max_spend_usd'])}"))
        if room <= 0:
            continue
        room = float(int(room))
        if room <= 0:
            continue
        alloc.append((c, room))
        scope_used[c["scope_id"]] += room
        remaining -= room
    trace.append({"tool": "allocate", "ranked": [(c["ad_id"], c["scope_id"]) for c in ok],
                  "alloc": [(c["ad_id"], c["scope_id"], a) for c, a in alloc]})
    return alloc, remaining


def allocate_reservation(req, ok, budget, inc, trace):
    """Full-budget reservations: project floor(price * outcomes/spend), net = n*(contribution-incentive)-price."""
    import math
    best, rows = None, []
    for c in ok:
        lim = c["ad_limit"]
        if not lim or lim["max_spend_usd"] is None:
            continue
        m = re.search(r"[Cc]ontribution (?:is )?\$(\d+(?:\.\d+)?)", lim["reason"])
        if not m:
            continue
        price, contrib = float(lim["max_spend_usd"]), float(m.group(1))
        cap = c["scope"]["max_spend_usd"]
        if price > budget or (cap is not None and price > cap):
            continue
        n = math.floor(price * c["outcomes"] / c["spend"] + 1e-9)
        net = n * (contrib - inc) - price
        c["refs"].append((lim["limit_id"], f"{c['ad_id']} signed terms: reservation ${price:g}, contribution ${contrib:g} per order; projected {n} orders, net ${net:.2f}"))
        c["projection"] = {"price": price, "contribution": contrib, "projected_outcomes": n, "net_value_usd": round(net, 2)}
        rows.append((c["ad_id"], c["scope_id"], n, round(net, 2)))
        if net > 0 and (best is None or net > best[1]):
            best = (c, net, price)
    trace.append({"tool": "allocate_reservation", "options": rows})
    if best is None:
        return [], budget
    return [(best[0], best[2])], budget - best[2]
