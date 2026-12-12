"""Reporting only: separates genuine model decisions from deterministic-fallback rows for one run.
Usage: python code/evaluation/split_report.py --traces T.json --output O.csv --evaluation E.md --requests R.csv [--usage U.json]"""
import argparse, collections, csv, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools import get_store, ROOT
from planner import build_candidates, allocate


def ev(c, a):  # expected confirmed outcomes bought by an allocation
    return sum(x * c_["outcomes"] / c_["spend"] for c_, x in a if c_["spend"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--evaluation", required=True); ap.add_argument("--requests", default=os.path.join(ROOT, "dataset", "marketing_requests.csv"))
    ap.add_argument("--usage", default=None)
    a = ap.parse_args()
    tr = json.load(open(a.traces, encoding="utf8"))
    ids = set(tr)
    reqs = {r["case_id"]: r for r in csv.DictReader(open(a.requests, encoding="utf8")) if r["case_id"] in ids}
    out = {r["case_id"]: r for r in csv.DictReader(open(a.output, encoding="utf8"))}
    verdict = {m[1]: (m[2], m[3]) for m in re.findall(r"^\| (case_\d+) \| (\S+) \| (PASS|WARN|FAIL) \| (.*) \|$", open(a.evaluation, encoding="utf8").read(), re.M) for m in [(0, m[0], m[2], m[3])]}
    modes = collections.defaultdict(list)
    for c, t in tr.items():
        modes[t["mode"]].append(c)
    print("## Cases by decision source")
    for m, cs in sorted(modes.items()):
        vc = collections.Counter(verdict.get(c, ("?",))[0] for c in cs)
        print(f"- {m}: {len(cs)} cases; verdicts {dict(vc)}")
    model = modes.get("model", [])
    fb = modes.get("deterministic_fallback", [])
    print("\n## Fallback cases (model unavailable/unusable)")
    for c in fb:
        print(f"- {c}: {'; '.join(tr[c]['notes'])[:160]}")
    store = get_store()
    same = worse = better = 0
    ratio = []
    diffs = []
    for c in model:
        r = reqs[c]; cands = build_candidates(store, r, [])
        det, _ = allocate(r, cands, store, [])
        row = json.loads(out[c]["allocations_json"])
        mine = sorted((x["ad_variant_id"], x["scope"]["scope_id"], x["allocation_usd"]) for x in row)
        base = sorted((x["ad_id"], x["scope_id"], y) for x, y in det)
        if mine == base:
            same += 1
        else:
            by = {(x["ad_id"], x["scope_id"]): x for x in cands}
            vm = sum(y * by[(i, s)]["outcomes"] / by[(i, s)]["spend"] for i, s, y in mine if (i, s) in by and by[(i, s)]["spend"])
            vb = ev(None, det)
            diffs.append((c, round(vm, 2), round(vb, 2)))
            worse += vm < vb - 1e-9; better += vm > vb + 1e-9
    n = len(model)
    print(f"\n## Allocation quality on model cases (n={n}) vs the validated rule-based planner")
    print(f"- identical allocation: {same}; different: {n - same} (fewer expected outcomes: {worse}, more: {better})")
    for d in diffs[:15]:
        print(f"  - {d[0]}: model expects {d[1]} outcomes vs planner {d[2]}  [{verdict.get(d[0], ('?', ''))[1][:90]}]")
    print("\n## Evidence quality on model cases")
    req_ev = sum(1 for c in model if any(t.get("phase") == "evidence" for t in tr[c]["trace"]))
    insp = sum(1 for c in model if any(t.get("tool") == "inspect_image" for t in tr[c]["trace"]))
    dropped = sum(1 for c in model for x in tr[c]["notes"] if x.startswith("creative dropped"))
    clamped = sum(1 for c in model for x in tr[c]["notes"] if "clamped" in x or "dropped" in x and not x.startswith("creative"))
    cr = sum(len(json.loads(out[c]["creative_recommendations_json"])) for c in model)
    print(f"- cases where the model requested extra evidence: {req_ev}; image/frame inspections: {insp}")
    print(f"- creative recommendations kept: {cr}; creative claims dropped by vetting: {dropped}; plan entries clamped/dropped by hard constraints: {clamped}")
    print("\n## Evaluation failures and warnings")
    for c, (v, why) in verdict.items():
        if v != "PASS" and c in ids:
            print(f"- {c} [{tr[c]['mode']}] {v}: {why[:170]}")
    if a.usage and os.path.isfile(a.usage):
        u = json.load(open(a.usage, encoding="utf8"))
        calls = u["calls"]
        tok = sum(x.get("total_tokens") or 0 for x in calls)
        print(f"\n## Usage\n- model calls: {len(calls)}; failed attempts: {len(u['failed_attempts'])}; tokens in {sum(x.get('prompt_tokens') or 0 for x in calls)} / out {sum(x.get('completion_tokens') or 0 for x in calls)} / total {tok}")
        print(f"- calls per case: {len(calls) / max(len(ids), 1):.2f}; calls per model-handled case: {len(calls) / max(n, 1):.2f}; cost reported ${sum(float(x.get('cost') or 0) for x in calls):.4f}")
        print("- models:", dict(collections.Counter(x['model'] for x in calls)))


if __name__ == "__main__":
    main()
