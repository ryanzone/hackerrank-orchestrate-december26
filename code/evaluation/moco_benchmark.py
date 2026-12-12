"""Does an exact optimiser (MILP, scipy/HiGHS) beat the current planner? Compares, for every request, the planner's
expected objective value against the MILP optimum under identical hard constraints (eligibility, confirmed primary,
secondary limit met, min-outcomes rule, scope caps, ad limits, budget, whole-dollar amounts).
Usage: python code/evaluation/moco_benchmark.py"""
import os, sys, json
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools import get_store, load_requests, ROOT
from planner import build_candidates, allocate, parse_unit_values
from enforce import min_outcomes


def feasible(req, cands):
    need = min_outcomes(req["question"])
    return [c for c in cands if c["scope"]["eligible"] == 1 and c["meets"] is True and c["cpo"] is not None and c["outcomes"] >= need]


def unit_gain(req, c):
    """Expected objective gain per dollar. cost_per_outcome / max_confirmed_outcomes: outcomes per $. net_value: net per $."""
    per = 1.0 / c["cpo"]
    if req["objective"] != "net_value":
        return per
    v = parse_unit_values(req["question"]).get(c["ad_id"], float(req["outcome_value_usd"]) if req["outcome_value_usd"] else 0.0)
    return per * (v - (float(req["incentive_cost_usd"]) if req["incentive_cost_usd"] else 0.0)) - 1.0


def milp_opt(req, cands):
    fs = feasible(req, cands)
    if not fs:
        return 0.0, []
    n = len(fs)
    g = np.array([unit_gain(req, c) for c in fs])
    ub = np.full(n, float(req["budget_usd"]))
    for i, c in enumerate(fs):
        if c["scope"]["max_spend_usd"] is not None:
            ub[i] = min(ub[i], c["scope"]["max_spend_usd"])
        if c["ad_limit"] and c["ad_limit"]["max_spend_usd"] is not None:
            ub[i] = min(ub[i], c["ad_limit"]["max_spend_usd"])
    rows, hi = [np.ones(n)], [float(req["budget_usd"])]
    for s in {c["scope_id"] for c in fs}:
        cap = next((c["scope"]["max_spend_usd"] for c in fs if c["scope_id"] == s), None)
        if cap is not None:
            rows.append(np.array([1.0 if c["scope_id"] == s else 0.0 for c in fs])); hi.append(cap)
    res = milp(-g, constraints=LinearConstraint(np.array(rows), -np.inf, np.array(hi)), integrality=np.ones(n), bounds=Bounds(np.zeros(n), ub))
    if not res.success:
        return None, []
    return float(-res.fun), [(fs[i]["ad_id"], fs[i]["scope_id"], round(res.x[i])) for i in range(n) if res.x[i] > 0.5]


def plan_value(req, alloc):
    return sum(unit_gain(req, c) * a for c, a in alloc)


def main():
    store = get_store()
    reqs = load_requests(os.path.join(ROOT, "dataset", "marketing_requests.csv"))
    rows, worse = [], []
    for r in reqs:
        if r["objective"] == "net_value" and "full-budget alternatives" in r["question"]:
            continue  # discrete reservation choice, not a continuous split
        c = build_candidates(store, r, [])
        alloc, _ = allocate(r, c, store, [])
        opt, _ = milp_opt(r, c)
        pv = plan_value(r, alloc)
        if opt is None:
            continue
        if r["objective"] == "net_value":  # planner only funds net-positive; MILP also only takes positive gain
            pass
        gap = opt - pv
        rows.append((r["case_id"], r["objective"], pv, opt, gap))
        if gap > 1e-6:
            worse.append((r["case_id"], r["objective"], round(pv, 4), round(opt, 4)))
    n = len(rows)
    print(f"cases compared: {n}; planner optimal in {n - len(worse)}; planner below MILP in {len(worse)}")
    print("max absolute gap:", max((x[4] for x in rows), default=0))
    for w in worse[:15]:
        print("  suboptimal:", w)
    json.dump({"compared": n, "planner_optimal": n - len(worse), "suboptimal": worse}, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "moco_benchmark.json"), "w"))


def adversarial():
    """Perturb budget, secondary limit and scope caps; planner must stay MILP-optimal under every perturbation."""
    import copy
    store = get_store()
    reqs = [r for r in load_requests(os.path.join(ROOT, "dataset", "marketing_requests.csv"))
            if not (r["objective"] == "net_value" and "full-budget alternatives" in r["question"])]
    n = bad = 0
    ex = []
    for r in reqs:
        for kind in ("budget_x0.5", "budget_x3", "limit_x0.7", "limit_x1.5", "caps_x0.5", "caps_x0"):
            q = dict(r)
            if kind.startswith("budget"):
                q["budget_usd"] = str(float(r["budget_usd"]) * float(kind.split("x")[1]))
            if kind.startswith("limit"):
                q["secondary_limit_pct"] = str(float(r["secondary_limit_pct"]) * float(kind.split("x")[1]))
            c = build_candidates(store, q, [])
            if kind.startswith("caps"):
                c = copy.deepcopy(c)
                for x in c:
                    if x["scope"]["max_spend_usd"] is not None:
                        x["scope"]["max_spend_usd"] = float(int(x["scope"]["max_spend_usd"] * float(kind.split("x")[1])))
            alloc, _ = allocate(q, c, store, [])
            opt, _ = milp_opt(q, c)
            if opt is None:
                continue
            n += 1
            used = sum(a for _, a in alloc)
            ok_feas = used <= float(q["budget_usd"]) + 1e-6
            if opt - plan_value(q, alloc) > 1e-6 or not ok_feas:
                bad += 1
                ex.append((r["case_id"], kind, round(plan_value(q, alloc), 3), round(opt, 3)))
    print(f"adversarial perturbations: {n}; planner suboptimal or infeasible in {bad}")
    for e in ex[:12]:
        print("  ", e)
    return n, bad, ex


if __name__ == "__main__":
    main()
    adversarial()
