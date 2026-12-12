"""Independent audit. Deliberately shares NO code with planner.py/tools.py/enforce.py: it re-derives the
feasible set, metrics and an optimal reference plan straight from the sqlite files with its own SQL."""
import json, os, re, sqlite3

DS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "dataset")


def q(db, sql, *a):
    c = sqlite3.connect(os.path.join(DS, db))
    c.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in c.execute(sql, a)]
    finally:
        c.close()


def feasible_set(req):
    """{(ad,scope): dict} for campaign ads in this case's scopes, from raw tables only."""
    as_of, cid = req["as_of"], req["case_id"]
    ev, met = req["success_event"], req["secondary_metric"]
    lim, opr = float(req["secondary_limit_pct"]), req["secondary_operator"]
    scopes = {s["scope_id"]: s for s in q("case_scopes.sqlite", "select * from case_scopes where case_id=?", cid)}
    ads = {a["ad_id"] for a in q("ads.sqlite", "select ad_id from ads where ad_source='campaign' and campaign_id=?", req["campaign_id"])}
    out = {}
    for sid in scopes:
        for d in q("delivery_report.sqlite", "select * from delivery_report where scope_id=? and delivery_date<=?", sid, as_of):
            if d["ad_id"] not in ads:
                continue
            o = out.setdefault((d["ad_id"], sid), {"spend": 0.0, "outs": 0, "p_ok": True, "sn": 0, "sd": 0, "s_ok": True, "n": 0})
            o["n"] += 1
            o["spend"] += d["spend_usd"]
            r = q("outcome_reports.sqlite", "select count from outcome_reports where delivery_id=? and event=? and reported_on<=? order by reported_on desc, report_id desc limit 1", d["delivery_id"], ev, as_of)
            if not r or r[0]["count"] is None:
                o["p_ok"] = False
            else:
                o["outs"] += r[0]["count"]
            r = q("secondary_reports.sqlite", "select numerator,denominator from secondary_reports where delivery_id=? and metric=? and reported_on<=? order by reported_on desc, report_id desc limit 1", d["delivery_id"], met, as_of)
            if not r or r[0]["numerator"] is None:
                o["s_ok"] = False
            else:
                o["sn"] += r[0]["numerator"]; o["sd"] += r[0]["denominator"]
    ops = {"<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b, "<": lambda a, b: a < b, ">": lambda a, b: a > b}
    for (ad, sid), o in out.items():
        sc = scopes[sid]
        o["eligible"], o["cap"] = sc["eligible"] == 1, sc["max_spend_usd"]
        o["cpo"] = o["spend"] / o["outs"] if o["p_ok"] and o["outs"] > 0 else None
        o["sec"] = o["sn"] / o["sd"] * 100 if o["s_ok"] and o["sd"] > 0 else None
        o["meets"] = ops[opr](round(o["sec"], 2), lim) if o["sec"] is not None else None
        l = q("ad_limits.sqlite", "select max_spend_usd from ad_limits where scope_id=? and ad_id=? and effective_on<=? and reported_on<=? order by effective_on desc, reported_on desc, limit_id desc limit 1", sid, ad, as_of, as_of)
        o["ad_limit"] = l[0]["max_spend_usd"] if l else None
    return out


def reference_plan(req, fs):
    """Independent greedy reference for cost_per_outcome / max_confirmed_outcomes. None for net_value."""
    if req["objective"] == "net_value":
        return None
    m = re.search(r"at least (\d+) confirmed", req["question"], re.I)
    need = int(m.group(1)) if m else 0
    ok = [(k, o) for k, o in fs.items() if o["eligible"] and o["meets"] is True and o["cpo"] is not None and o["outs"] >= need]
    ok.sort(key=lambda t: (t[1]["cpo"], t[0]))
    rem, used, plan = float(req["budget_usd"]), {}, {}
    for (ad, sid), o in ok:
        room = rem
        if o["cap"] is not None:
            room = min(room, o["cap"] - used.get(sid, 0))
        if o["ad_limit"] is not None:
            room = min(room, o["ad_limit"])
        room = int(max(room, 0))
        if room:
            plan[(ad, sid)] = room; used[sid] = used.get(sid, 0) + room; rem -= room
    return plan, rem


def expected_outcomes(fs, plan):
    return sum(a * fs[k]["outs"] / fs[k]["spend"] for k, a in plan.items() if fs[k]["spend"])


def audit(req, row, tr):
    """Returns (fails, warns, notes). row = parsed output row (dict of parsed JSON + scalars); tr = trace entry or None."""
    fails, warns, notes = [], [], []
    fs = feasible_set(req)
    budget = float(req["budget_usd"])
    alloc = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in row["allocations_json"]}
    used = {}
    for (ad, sid), amt in alloc.items():
        o = fs.get((ad, sid))
        if o is None:
            fails.append(f"I1 {ad}@{sid} has no delivery record in this case"); continue
        if not o["eligible"]:
            fails.append(f"I2 {ad}@{sid} scope ineligible")
        if o["meets"] is not True:
            fails.append(f"I3 {ad}@{sid} secondary limit not met/unknown (independent recompute)")
        if o["cpo"] is None:
            fails.append(f"I4 {ad}@{sid} primary not confirmed")
        if o["ad_limit"] is not None and amt > o["ad_limit"] + 1e-6:
            fails.append(f"I5 {ad}@{sid} exceeds ad limit")
        used[sid] = used.get(sid, 0) + amt
        if abs(amt - round(amt)) > 1e-9:
            warns.append(f"{ad}@{sid} non-integer amount")
    for sid, t in used.items():
        caps = [o["cap"] for (a, s), o in fs.items() if s == sid and o["cap"] is not None]
        if caps and t > caps[0] + 1e-6:
            fails.append(f"I6 scope {sid} total {t} exceeds cap {caps[0]}")
    if sum(alloc.values()) > budget + 1e-6:
        fails.append("I7 over budget")
    m = re.search(r"at least (\d+) confirmed", req["question"], re.I)
    if m:
        for k in alloc:
            if k in fs and fs[k]["outs"] < int(m.group(1)):
                fails.append(f"I8 {k[0]}@{k[1]} below required {m.group(1)} confirmed outcomes")
    # metric values reported for each decision row
    for mm in row["decision_metrics_json"]:
        k = (mm["ad_variant_id"], mm["scope"]["scope_id"])
        o = fs.get(k)
        if not o:
            fails.append(f"I9 metrics for unknown {k}"); continue
        v = mm["primary"]["value"]
        if o["cpo"] is not None and (v is None or abs(v - o["cpo"]) > 0.011):
            fails.append(f"I10 {k} cost per outcome {v} != recomputed {o['cpo']:.4f}")
        sv = mm["secondary"]["value"]
        if o["sec"] is not None and (sv is None or abs(sv - o["sec"]) > 0.011):
            fails.append(f"I11 {k} secondary {sv} != recomputed {o['sec']:.4f}")
        if mm["secondary"]["meets_limit"] is not None and o["meets"] is not None and mm["secondary"]["meets_limit"] != o["meets"]:
            fails.append(f"I12 {k} meets_limit flag wrong")
    # recommendation quality vs independent reference
    ref = reference_plan(req, fs)
    if ref is None:
        notes.append("quality: net_value objective, no independent optimum computed")
    else:
        plan, rem = ref
        mine, best = expected_outcomes(fs, alloc) if alloc else 0, expected_outcomes(fs, plan)
        if best and mine < best * 0.98:
            warns.append(f"Q1 plan expects {mine:.1f} outcomes vs independent reference {best:.1f}")
        if set(alloc) != set(plan):
            notes.append(f"quality: placements differ from reference ({sorted(set(alloc))} vs {sorted(plan)})")
    # creative claims
    for c in row["creative_recommendations_json"]:
        ad = c.get("ad_variant_id")
        rf = str(c.get("reference") or "")
        tm = [(int(m) * 60 + int(s)) * 1000 + (int((f + "00")[:3]) if f else 0) for m, s, f in re.findall(r"(\d{1,2}):(\d\d)(?:\.(\d{1,3}))?", rf)]
        if tm:
            dls = [d["delivery_id"] for d in q("delivery_report.sqlite", "select delivery_id from delivery_report where ad_id=? and delivery_date<=?", ad, req["as_of"])]
            hit = False
            for d in dls:
                for s in q("video_segment_metrics.sqlite", "select * from video_segment_metrics where delivery_id=? and reported_on<=?", d, req["as_of"]):
                    if any(t in (s["segment_start_ms"], s["segment_end_ms"]) for t in tm):
                        hit = True
            if not hit:
                fails.append(f"I13 creative timestamp {rf} for {ad} matches no segment record")
        if ad and c.get("element") and re.search(r"copy|headline|cta", c["element"], re.I) and rf:
            a = q("ads.sqlite", "select ad_copy, cta from ads where ad_id=?", ad)
            qt = rf.strip(" \"'.")[:60].lower()
            if a and qt not in ((a[0]["ad_copy"] or "") + " " + (a[0]["cta"] or "")).lower():
                fails.append(f"I14 quoted copy for {ad} not found in ad record")
    # completed comparisons
    for c in row["comparisons_json"]:
        if c.get("status") == "analyzed":
            arms = q("ab_tests.sqlite", "select distinct arm_id, reported_on from ab_tests where comparison_id=?", c["comparison_id"])
            if not arms:
                fails.append(f"I15 comparison {c['comparison_id']} unknown")
            elif any(a["reported_on"] > req["as_of"] for a in arms):
                fails.append(f"I16 comparison {c['comparison_id']} not yet reported at as_of")
        elif c.get("status") == "proposed":
            mt = re.search(r"\$(\d+(?:\.\d+)?)\s+of media per arm", req["question"])
            fee = re.search(r"\$(\d+(?:\.\d+)?)\s+(?:one-time\s+)?(?:setup|fee)", req["question"])
            if mt and "estimated_cost_usd" in c:
                exp = 2 * float(mt.group(1)) + (float(fee.group(1)) if fee else 0)
                if abs(c["estimated_cost_usd"] - exp) > 0.01:
                    warns.append(f"T1 test cost {c['estimated_cost_usd']} vs independent {exp}")
            if c.get("result_date") and c.get("start_date"):
                from datetime import date, timedelta
                try:
                    exp = date.fromisoformat(c["start_date"]) + timedelta(days=int(c["delivery_days"]) + int(c["review_days"]))
                    if exp.isoformat() != c["result_date"]:
                        fails.append(f"D1 result_date {c['result_date']} != start + delivery + review = {exp}")
                    if c.get("deadline") and c.get("sample_size_per_arm") is not None:
                        ok = exp <= date.fromisoformat(c["deadline"]) and c["available_per_arm"] >= c["sample_size_per_arm"]
                        if c.get("fits_deadline") != ok:
                            fails.append(f"D2 fits_deadline {c.get('fits_deadline')} but recomputed {ok}")
                except (KeyError, TypeError, ValueError) as e:
                    fails.append(f"D3 malformed timing fields: {e}")
            if "estimated_cost_usd" in c and c["fits_budget"] != (c["estimated_cost_usd"] <= c["available_for_test_usd"] + 1e-9):
                fails.append("T2 fits_budget inconsistent")
    # rationale numbers must be traceable
    known = {round(float(x), 2) for x in [budget, row["unallocated_budget_usd"]]}
    for v in alloc.values():
        known.add(round(v, 2))
    vals = list(alloc.values())
    known.add(round(sum(vals), 2))
    for i_, v_ in enumerate(vals):
        known.add(round(budget - v_, 2))
        for w_ in vals[i_ + 1:]:
            known.add(round(v_ + w_, 2))
    for o in fs.values():
        for x in (o["cpo"], o["spend"], o["cap"], o["ad_limit"]):
            if x is not None:
                known.add(round(x, 2))
    for c in row["comparisons_json"]:
        for k in ("estimated_cost_usd", "available_for_test_usd"):
            if c.get(k) is not None:
                known.add(round(float(c[k]), 2))
    bad = []
    for n in re.findall(r"\$(\d+(?:\.\d+)?)", row["rationale"]):
        if round(float(n), 2) not in known and not any(abs(float(n) - k) < 0.011 for k in known):
            bad.append(n)
    if bad:
        warns.append(f"R1 rationale dollar figures not traceable to records/plan: {bad[:4]}")
    # agent trace
    if tr is not None:
        if tr["mode"] == "deterministic_fallback":
            warns.append("A1 model failed; deterministic fallback used")
        elif tr["mode"] == "model":
            real = [t for t in tr["tools_called"] if not t.endswith("(prefetch)")]
            names = [t.replace("(prefetch)", "") for t in tr["tools_called"]] + (["get_ad_creative"] if "ad_metadata(prefetch)" in tr["tools_called"] else [])
            if not any(t.get("phase") in ("investigate", "decide_batch") for t in tr["trace"]):
                fails.append("A2 no model investigation/decision phase recorded")
            if row["creative_recommendations_json"] and not any(t in names for t in ("get_video_segments", "inspect_image", "get_ad_creative")):
                fails.append("A4 creative recommendation without any creative tool call")
            if any(re.search(r"image|photo|visual", c.get("element", ""), re.I) for c in row["creative_recommendations_json"]) and "inspect_image" not in names:
                fails.append("A5 image claim without inspect_image")
    return fails, warns, notes
