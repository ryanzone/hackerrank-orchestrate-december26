"""Deterministic test pricing + deadline feasibility from signed slot terms in ad_limits.reason.
Rule stated in the records: result date = start date + full delivery days + full review days (start = day zero).
delivery days = ceil(required users per arm / users delivered per arm per day). All dates visible at as_of only."""
import math
import re
from datetime import date, timedelta

MONTHS = {m: i + 1 for i, m in enumerate("January February March April May June July August September October November December".split())}
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
MD = r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})"


def _n(s):
    s = s.lower()
    return WORDS.get(s) if s in WORDS else int(s)


def parse_md(text, year):
    m = re.search(MD, text)
    return date(year, MONTHS[m.group(1)], int(m.group(2))) if m else None


def parse_start(text, year):
    m = re.search(r"begins (\d{4})-(\d\d)-(\d\d)", text)
    if m:
        return date(int(m[1]), int(m[2]), int(m[3]))
    m = re.search(r"(?:test slot is|slot is|Start|starts?)\s+" + MD, text)
    return date(year, MONTHS[m.group(1)], int(m.group(2))) if m else None


def request_deadline(question, as_of):
    """Result deadline stated in the request text (e.g. 'by January 31'); None when the request gives none."""
    return parse_md(question, int(as_of[:4]))


def parse_options(reason, year):
    """Return list of slot options parsed from one signed-terms record. Empty if the record has no timing rule."""
    if not re.search(r"day zero|result date", reason, re.I):
        return []
    review = re.search(r"(\w+) (?:more )?days after delivery", reason, re.I)
    review = _n(review.group(1)) if review else None
    start = parse_start(reason, year)
    opts = []
    # named options, e.g. "Standard costs $28 total, needs 24 assigned users per arm, has 30 available per arm ..., delivers 12 per arm per day."
    for nm, body in re.findall(r"(Standard|Accelerated)\s+(costs[^.]*)\.", reason):
        cost = re.search(r"costs \$(\d+(?:\.\d+)?) total", body)
        need = re.search(r"needs (\d+)", body)
        avail = re.search(r"(?:has|and has) (\d+)(?: approved unique users)? (?:available )?per arm", body)
        daily = re.search(r"(?:delivers|deliver) (\d+) per arm per day", body)
        opts.append({"name": nm.lower(), "cost": float(cost[1]) if cost else None, "need": int(need[1]) if need else None,
                     "available": int(avail[1]) if avail else None, "daily": int(daily[1]) if daily else None})
    if opts:
        for o in opts:
            o.update(review_days=review, start=start)
        return opts
    media = re.search(r"\$(\d+(?:\.\d+)?)\s+(?:for each arm|per arm)", reason)
    fee = re.search(r"(?:setup|readout setup)[^.$]*\$(\d+(?:\.\d+)?)", reason)
    need = re.search(r"(?:must book|takes) (\d+)", reason)
    avail = re.search(r"(\d+) available per arm", reason)
    daily = re.search(r"(\d+) assigned per arm per day", reason) or re.search(r"assign (\d+) per arm (?:each|per) day", reason)
    cost = None
    if media:
        cost = 2 * float(media[1]) + (float(fee[1]) if fee else 0.0)
    return [{"name": "signed slot", "cost": cost, "need": int(need[1]) if need else None, "available": int(avail[1]) if avail else None,
             "daily": int(daily[1]) if daily else None, "review_days": review, "start": start}]


def assess(opt, deadline, remaining):
    """Compute feasibility fields for one parsed option."""
    r = {"option": opt["name"], "estimated_cost_usd": opt["cost"], "required_per_arm": opt["need"], "available_per_arm": opt["available"],
         "delivered_per_arm_per_day": opt["daily"], "review_days": opt["review_days"]}
    sample_ok = opt["need"] is not None and opt["available"] is not None and opt["available"] >= opt["need"]
    r["sample_available"] = sample_ok
    ok_time = None
    if opt["need"] and opt["daily"] and opt["review_days"] is not None and opt["start"]:
        dd = math.ceil(opt["need"] / opt["daily"])
        res = opt["start"] + timedelta(days=dd + opt["review_days"])
        r.update(start_date=opt["start"].isoformat(), delivery_days=dd, result_date=res.isoformat())
        if deadline:
            r["deadline"] = deadline.isoformat()
            ok_time = res <= deadline
    r["fits_deadline_option"] = None if ok_time is None else (ok_time and sample_ok)
    r["fits_budget_option"] = None if opt["cost"] is None else opt["cost"] <= remaining + 1e-9
    return r


def timing_terms(store, req, case_scope_ids):
    """Latest signed record (effective and reported by as_of) per scope/ad that carries a timing rule."""
    as_of, year = req["as_of"], int(req["as_of"][:4])
    out = []
    rows = store.limits_for_scopes(case_scope_ids, as_of)
    seen = set()
    for r in rows:
        k = (r["scope_id"], r["ad_id"])
        opts = parse_options(r["reason"], year)
        if opts and k not in seen:
            seen.add(k)
            out.append({"limit_id": r["limit_id"], "scope_id": r["scope_id"], "ad_id": r["ad_id"], "effective_on": r["effective_on"], "options": opts})
    return out


def evaluate(store, req, case_scope_ids, remaining):
    """Returns None when no timing terms apply; else dict with per-option assessments and the chosen option."""
    terms = timing_terms(store, req, case_scope_ids)
    if not terms:
        return None
    deadline = request_deadline(req["question"], req["as_of"])
    assessed = [(t, assess(o, deadline, remaining)) for t in terms[:1] for o in t["options"]]
    feasible = [a for _, a in assessed if a["fits_deadline_option"] is True or (deadline is None and a["sample_available"])]
    pool = feasible or [a for _, a in assessed]
    chosen = max(pool, key=lambda a: (a["required_per_arm"] or 0, -(a["estimated_cost_usd"] or 0)))
    src = assessed[0][0]
    return {"limit_id": src["limit_id"], "deadline": deadline.isoformat() if deadline else None, "chosen": chosen,
            "options": [a for _, a in assessed], "any_fits": bool(feasible)}
