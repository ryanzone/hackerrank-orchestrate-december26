"""Turn planner output into the eight output.csv cells."""
import json, re
from planner import num, mmss, OPS
import deadline as dl


def money(x):
    return f"${num(x)}"


def test_pricing(question):
    m = re.search(r"\$(\d+(?:\.\d+)?)\s*(?:of media\s*)?(?:for each arm|per arm|per-arm|for each variant|each arm)", question, re.I)
    fee = re.search(r"\$(\d+(?:\.\d+)?)\s*(?:one-time|setup|set-up|review|production)?\s*(?:fee|setup)", question, re.I)
    return (float(m.group(1)) if m else None, float(fee.group(1)) if fee else 0.0)


def wants_test(q):
    return bool(re.search(r"\btest\b|A/B|follow-up|experiment|compare", q, re.I))


def build_row(store, req, cands, alloc, remaining, trace, decision=None, vetted_creatives=None):
    as_of = req["as_of"]
    q = req["question"]
    metric = req["secondary_metric"]
    cid = req["case_id"]
    budget = float(req["budget_usd"])
    sec_limit = float(req["secondary_limit_pct"])
    scope_ref = lambda c: {"scope_id": c["scope_id"]}
    refs = [{"source_id": cid, "detail": f"Budget {money(budget)}, objective {req['objective']}, cutoff {as_of}, {metric} {req['secondary_operator']} {num(sec_limit)}%"}]
    used = set()

    def ref(sid, detail):
        if sid not in used:
            used.add(sid); refs.append({"source_id": sid, "detail": detail})

    allocations = [{"ad_variant_id": c["ad_id"], "scope": scope_ref(c), "allocation_usd": num(a)} for c, a in alloc]
    funded = {(c["ad_id"], c["scope_id"]) for c, _ in alloc}

    metrics = []
    for c in sorted(cands, key=lambda c: (c["scope"]["eligible"] != 1, c["cpo"] is None, c["cpo"] or 0)):
        if c["scope"]["eligible"] != 1:
            continue
        metrics.append({
            "ad_variant_id": c["ad_id"], "scope": scope_ref(c),
            "spend_usd": num(c["spend"]), "qualifying_outcomes": c["outcomes"] if c["p_status"] == "confirmed" else None,
            "primary": {"name": req["objective"] if req["objective"] != "net_value" else "cost_per_outcome",
                        "value": num(c["cpo"]) if c["cpo"] is not None else None, "unit": "USD",
                        "status": c["p_status"] if c["cpo"] is not None or c["p_status"] == "pending" else "unavailable"},
            "secondary": {"name": metric, "value": num(c["s_val"]) if c["s_val"] is not None else None,
                          "unit": "percent", "status": c["s_status"], "operator": req["secondary_operator"],
                          "limit": num(sec_limit), "meets_limit": c["meets"]}})
        for sid, d in c["refs"]:
            ref(sid, d)
        for d in c["deliveries"]:
            pass
    for c, a in alloc:
        ref(c["scope_id"], f"Eligible placement in {c['scope']['region'] or c['scope']['country']}, scope cap {money(c['scope']['max_spend_usd']) if c['scope']['max_spend_usd'] is not None else 'none'}")
        for d in c["deliveries"][:2]:
            ref(d, f"{c['ad_id']} ran in {c['scope']['region'] or c['scope']['country']}; spend {money(c['spend'])}, {c['impressions']} impressions, {c['clicks']} clicks")
        if c["ad_limit"]:
            ref(c["ad_limit"]["limit_id"], f"Ad-specific limit {money(c['ad_limit']['max_spend_usd'])} effective {c['ad_limit']['effective_on']}")
    # ineligible scopes noted
    for c in cands:
        if c["scope"]["eligible"] != 1:
            ref(c["scope_id"], f"Scope not eligible for this case; {c['ad_id']} excluded")

    # comparisons
    all_dels = [d for c in cands for d in c["deliveries"]]
    comps = []
    ab = store.comparisons_for(all_dels, as_of)
    bydel = {d: c for c in cands for d in c["deliveries"]}
    for comp_id, rows in ab.items():
        arms = sorted({r["arm_id"] for r in rows})
        arm_stats = {}
        for arm in arms:
            ds = [r["delivery_id"] for r in rows if r["arm_id"] == arm]
            sp = sum(bydel[d]["spend"] for d in ds if d in bydel)
            parts = []
            for d in ds:
                cc = bydel.get(d)
                if not cc:
                    continue
                parts.append(f"{cc['ad_id']}: spend {money(cc['spend'])}, {cc['outcomes']} outcomes ({cc['p_status']}), "
                             f"{metric} {'%.2f%%' % cc['s_val'] if cc['s_val'] is not None else cc['s_status']}"
                             f"{'' if cc['meets'] is None else (' meets limit' if cc['meets'] else ' misses limit')}")
            arm_stats[arm] = (ds, parts)
        first = rows[0]
        comps.append({"status": "analyzed", "comparison_id": comp_id, "arms": arms,
                      "varied": [first["changed_element"]], "held_fixed": [first["held_fixed"]],
                      "finding": "; ".join(f"{a} ({', '.join(ds)}): " + " | ".join(p) for a, (ds, p) in arm_stats.items()),
                      "deliveries": {a: ds for a, (ds, _) in arm_stats.items()}})
        ref(comp_id, f"Completed comparison visible at {as_of}; changed element: {first['changed_element']}")

    # creative recommendations
    creatives = []
    top = alloc[0][0] if alloc else None
    if decision is None and top is not None and re.search(r"video|opening|timestamp|creative|copy|image|message|headline|wording|photo", q, re.I):
        segs = []
        for c, _ in alloc:
            for d in c["deliveries"]:
                for s in store.segments(d, as_of):
                    segs.append((c, s))
        ad = store.ad(top["ad_id"])
        best = None
        if segs:
            best = max(segs, key=lambda cs: (cs[1]["cta_clicks"] or 0) / max(cs[1]["playbacks_at_start"], 1))
        if best:
            c, s = best
            rng = f"{mmss(s['segment_start_ms'])}–{mmss(s['segment_end_ms'])}"
            creatives.append({"ad_variant_id": c["ad_id"], "element": "video opening",
                              "proposed_change": f"Test opening with the {rng} segment, which drew {s['cta_clicks']} CTA clicks from {s['playbacks_at_start']} playbacks.",
                              "reference": rng, "source_id": s["segment_report_id"]})
            ref(s["segment_report_id"], f"{c['ad_id']} segment {rng}: {s['playbacks_at_start']} playbacks at start, {s['playbacks_at_end']} at end, {s['cta_clicks']} CTA clicks")
        elif ad and ad["ad_copy"]:
            line = ad["ad_copy"].split(". ")[0].strip()
            creatives.append({"ad_variant_id": ad["ad_id"], "element": "copy opening line",
                              "proposed_change": "Keep the funded copy; test a tighter opening that leads with the offer and CTA.",
                              "reference": line[:200], "source_id": ad["ad_id"]})
            ref(ad["ad_id"], f"Live copy and CTA ({ad['cta']}) for funded ad")

    model_mode = decision is not None
    if model_mode:
        creatives = vetted_creatives or []
        for cr in creatives:
            sid = cr.get("source_id")
            if sid:
                ref(sid, f"Creative evidence for {cr['ad_variant_id']}: {cr['element']} ({cr['reference'][:120]})")
    # proposed test
    pt = (decision or {}).get("proposed_test") if model_mode else None
    if model_mode:
        if isinstance(pt, dict) and pt.get("arms") and pt.get("varied") and pt.get("decision_rule"):
            as_list = lambda v: [str(x) for x in v] if isinstance(v, list) else [str(v)]
            t = {"status": "proposed", "comparison_id": None, "arms": as_list(pt["arms"]), "varied": as_list(pt["varied"]),
                 "held_fixed": as_list(pt.get("held_fixed") or []), "decision_rule": str(pt["decision_rule"])[:500]}
            per_arm, fee = test_pricing(q)
            if per_arm is not None:
                cost = 2 * per_arm + fee
                t.update(estimated_cost_usd=num(cost), available_for_test_usd=num(remaining), fits_budget=cost <= remaining + 1e-9)
            comps.append(t)
    elif wants_test(q) and top is not None and not (comps and not re.search(r"propose|follow-up|next test|draft|sketch|specify|design", q, re.I)):
        per_arm, fee = test_pricing(q)
        vid = bool(creatives and creatives[0]["element"] == "video opening")
        el = "opening scene" if vid else "copy line"
        t = {"status": "proposed", "comparison_id": None,
             "arms": [f"A: {top['ad_id']} current {el}", f"B: {top['ad_id']} with revised {el}"],
             "varied": [el], "held_fixed": ["audience", "placement", "offer", "CTA", "dates", "spend per arm"],
             "decision_rule": f"Switch to B if cost per outcome falls and {metric} stays {req['secondary_operator']} {num(sec_limit)}% after both arms settle. Otherwise keep A."}
        if per_arm is not None:
            cost = 2 * per_arm + fee
            t.update(estimated_cost_usd=num(cost), available_for_test_usd=num(remaining), fits_budget=cost <= remaining + 1e-9)
        comps.append(t)

    # signed slot terms: price both arms and decide whether the result lands by the request's deadline
    ev = dl.evaluate(store, req, [s["scope_id"] for s in store.case_scopes(cid)], remaining) if (wants_test(q) or re.search(r"result by|readout|settle|trial|review (is|date)|result deadline", q, re.I)) else None
    if ev:
        prop = next((c for c in comps if c.get("status") == "proposed"), None)
        if prop is None:
            prop = {"status": "proposed", "comparison_id": None, "arms": ["A: current creative", "B: revised creative"], "varied": ["creative element named in the request"],
                    "held_fixed": ["audience", "placement", "offer", "CTA", "spend per arm"],
                    "decision_rule": f"Switch to B if cost per outcome falls and {metric} stays {req['secondary_operator']} {num(sec_limit)}% once both arms settle."}
            comps.append(prop)
        ch = ev["chosen"]
        if ch["estimated_cost_usd"] is not None:
            prop.update(estimated_cost_usd=num(ch["estimated_cost_usd"]), available_for_test_usd=num(remaining),
                        fits_budget=ch["estimated_cost_usd"] <= remaining + 1e-9)
        prop.update(slot_option=ch["option"], sample_size_per_arm=ch["required_per_arm"], available_per_arm=ch["available_per_arm"],
                    delivery_days=ch.get("delivery_days"), review_days=ch["review_days"], start_date=ch.get("start_date"), result_date=ch.get("result_date"))
        if ev["deadline"] and ch.get("result_date"):
            prop.update(deadline=ev["deadline"], fits_deadline=ch["fits_deadline_option"])
        if len(ev["options"]) > 1:
            prop["slot_options"] = [{k: o.get(k) for k in ("option", "estimated_cost_usd", "required_per_arm", "available_per_arm", "result_date", "fits_deadline_option")} for o in ev["options"]]
        ref(ev["limit_id"], f"Signed slot terms: {ch['option']}, {ch['required_per_arm']} per arm needed, {ch['available_per_arm']} available, result {ch.get('result_date')} vs deadline {ev['deadline']}")
    unalloc = budget - sum(a for _, a in alloc)
    if model_mode and str(decision.get('rationale') or '').strip():
        rationale = str(decision['rationale']).strip()[:1500]
        if decision.get('uncertainty'):
            rationale += ' Uncertainty: ' + str(decision['uncertainty']).strip()[:400]
    elif alloc:
        names = "; ".join(f"{c['ad_id']} in {c['scope']['region'] or c['scope']['country']} ({money(a)}, {money(c['cpo'])} per outcome, {metric} {('%.2f%%' % c['s_val'])})" for c, a in alloc)
        rationale = (f"Fund {names}. Only eligible placements with settled primary results and the secondary limit met at {as_of} were used; "
                     f"allocations respect scope caps and ad limits. {money(unalloc)} stays unallocated because no further supported placement has room.")
    else:
        rationale = f"No eligible, settled placement meets the {metric} limit at {as_of}; keep all {money(budget)} unallocated."
    return {"case_id": cid, "allocations_json": allocations, "unallocated_budget_usd": num(unalloc),
            "decision_metrics_json": metrics, "creative_recommendations_json": creatives,
            "comparisons_json": comps, "evidence_refs_json": refs, "rationale": rationale}
