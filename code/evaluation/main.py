"""Evaluator: audits output.csv case by case against raw dataset records.
Usage: python code/evaluation/main.py  -> writes evaluation.md and usage_report.md"""
import csv, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from tools import Store, load_requests, ROOT
import independent, validate_output

store = Store()
TABLES = [("outcome-report_", store.outc, "outcome_reports", "report_id"),
          ("secondary-report_", store.sec, "secondary_reports", "report_id"),
          ("delivery_", store.deliv, "delivery_report", "delivery_id"),
          ("ad-limit_", store.limits, "ad_limits", "limit_id"),
          ("video-segment_", store.vid, "video_segment_metrics", "segment_report_id"),
          ("scope_", store.scopes, "case_scopes", "scope_id"),
          ("ab-test_", store.ab, "ab_tests", "comparison_id"),
          ("ad_", store.ads, "ads", "ad_id")]
DATE = {"outcome_reports": "reported_on", "secondary_reports": "reported_on", "delivery_report": "delivery_date",
        "ad_limits": "reported_on", "video_segment_metrics": "reported_on", "ab_tests": "reported_on"}


def lookup(source_id):
    for prefix, db, table, key in TABLES:
        if source_id.startswith(prefix):
            r = db.execute(f"select * from {table} where {key}=?", (source_id,)).fetchone()
            return table, (dict(r) if r else None)
    return None, None


def check(req, row):
    fails, warns, steps = [], [], []
    cid, as_of, budget = req["case_id"], req["as_of"], float(req["budget_usd"])
    try:
        J = {c: json.loads(row[c]) for c in row if c.endswith("_json")}
    except Exception as e:
        return ["invalid JSON: %s" % e], [], ["parse"]
    steps.append("json-schema")
    scopes = {s["scope_id"]: s for s in store.case_scopes(cid)}
    # --- Evidence
    srcs = [e["source_id"] for e in J["evidence_refs_json"]]
    if cid not in srcs:
        fails.append("case record not cited")
    for s in srcs:
        if s == cid:
            continue
        t, rec = lookup(s)
        if t is None:
            warns.append(f"unrecognised source {s}")
        elif rec is None:
            fails.append(f"cited source {s} not in dataset")
        elif t in DATE and rec.get(DATE[t]) and rec[DATE[t]] > as_of:
            fails.append(f"{s} postdates as_of {as_of}")
    steps.append("evidence-cutoff")
    # --- Decision
    allocs = J["allocations_json"]
    total = sum(a["allocation_usd"] for a in allocs)
    if total > budget + 1e-6:
        fails.append(f"allocations {total} exceed budget {budget}")
    if abs((budget - total) - float(row["unallocated_budget_usd"])) > 0.01:
        fails.append("unallocated_budget_usd does not reconcile")
    per_scope = {}
    mets = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in J["decision_metrics_json"]}
    for a in allocs:
        sid, ad_id, amt = a["scope"]["scope_id"], a["ad_variant_id"], a["allocation_usd"]
        sc = scopes.get(sid)
        if sc is None or sc["eligible"] != 1:
            fails.append(f"{ad_id}/{sid} not an eligible scope for this case"); continue
        ad = store.ad(ad_id)
        if not ad or ad["ad_source"] != "campaign" or ad["campaign_id"] != req["campaign_id"]:
            fails.append(f"{ad_id} not a campaign ad")
        per_scope[sid] = per_scope.get(sid, 0) + amt
        lim = store.ad_limit(sid, ad_id, as_of)
        if lim and lim["max_spend_usd"] is not None and amt > lim["max_spend_usd"] + 1e-6:
            fails.append(f"{ad_id}/{sid} {amt} exceeds ad limit {lim['max_spend_usd']}")
        m = mets.get((ad_id, sid))
        if not m:
            fails.append(f"no decision metrics for funded {ad_id}/{sid}")
        elif m["secondary"]["meets_limit"] is not True:
            fails.append(f"funded {ad_id}/{sid} lacks confirmed secondary pass")
        elif m["primary"]["status"] != "confirmed":
            fails.append(f"funded {ad_id}/{sid} primary not confirmed")
    for sid, tot in per_scope.items():
        cap = scopes[sid]["max_spend_usd"]
        if cap is not None and tot > cap + 1e-6:
            fails.append(f"scope {sid} total {tot} exceeds cap {cap}")
    steps.append("budget-scope-limit")
    # --- Reasoning: recompute primary + secondary metric from raw records
    for m in J["decision_metrics_json"]:
        sid, ad_id = m["scope"]["scope_id"], m["ad_variant_id"]
        dels = [d for d in store.deliveries([sid], as_of) if d["ad_id"] == ad_id]
        spend = sum(d["spend_usd"] for d in dels)
        outs = [store.outcome(d["delivery_id"], req["success_event"], as_of) for d in dels]
        if all(o and o["count"] is not None for o in outs) and outs:
            n = sum(o["count"] for o in outs)
            if n and m["primary"]["value"] is not None and abs(spend / n - m["primary"]["value"]) > 0.01:
                fails.append(f"{ad_id}/{sid} cost per outcome mismatch")
        ss = [store.secondary(d["delivery_id"], req["secondary_metric"], as_of) for d in dels]
        if ss and all(s and s["numerator"] is not None for s in ss):
            den = sum(s["denominator"] for s in ss)
            if den:
                v = sum(s["numerator"] for s in ss) / den * 100
                if m["secondary"]["value"] is None or abs(v - m["secondary"]["value"]) > 0.01:
                    fails.append(f"{ad_id}/{sid} secondary mismatch")
    steps.append("metric-recompute")
    for c in J["comparisons_json"]:
        if c["status"] == "proposed":
            if not c.get("decision_rule") or not c.get("varied") or not c.get("held_fixed"):
                fails.append("proposed test missing varied/held_fixed/decision_rule")
            if "estimated_cost_usd" in c and c["fits_budget"] != (c["estimated_cost_usd"] <= c["available_for_test_usd"] + 1e-9):
                fails.append("fits_budget inconsistent")
        else:
            if c["comparison_id"] not in srcs:
                warns.append(f"{c['comparison_id']} not cited")
    steps.append("comparison-design")
    if not allocs and not re.search(r"no eligible|unallocated|no allocation|not fund|budget (is|of) (usd )?\$?0", row["rationale"], re.I):
        warns.append("empty allocation without explanation")
    if re.search(r"video|timestamp|opening", req["question"], re.I) and not J["creative_recommendations_json"]:
        warns.append("question implies creative detail but none cited")
    return fails, warns, steps


USAGE_PATH = os.path.join(HERE, "usage_raw.json")


def run_section(u):
    r = u.get("run")
    if not r:
        return ""
    c, ch = r.get("counters", {}), r.get("cache", {})
    rates = ", ".join(f"{k} {v['hit_rate']:.0%} ({v['hits']}/{v['hits'] + v['misses']})" for k, v in ch.items() if v.get("hit_rate") is not None)
    return f"""
## Run performance (this invocation of `python code/main.py`)

- Workers: {r['workers']}, decision batch size: up to {r['batch_size']}; elapsed this invocation: {r['elapsed_s_this_invocation']} s ({r['avg_s_per_case_this_invocation']} s per request; cases served from the persistent case cache cost no time)
- Persistent case-cache hit rate: {r['case_cache_hit_rate']:.1%}; investigation-cache hits: {c.get('inv_cache_hits', 0)}
- Decision batches: {c.get('batches', 0)} calls, size histogram {c.get('batch_sizes', {})}; unusable batch outputs: {c.get('batch_parse_failures', 0)}; solo retries: {c.get('solo_retries', 0)}
- In-memory data/evidence cache hit rates: {rates}
- Model latency per call (seconds): mean {r['model_latency_s']['mean']}, sum {r['model_latency_s']['sum']}
- Failed attempts retried with backoff or fallback model: {r['failed_attempts']}
"""


def usage_report(n_req):
    p = USAGE_PATH
    if not os.path.isfile(p):
        return "# Token usage and cost\n\nNo model usage record found (usage_raw.json missing); run `python code/main.py` first.\n"
    u = json.load(open(p, encoding="utf8"))
    per = {}
    for c in u["calls"]:
        d = per.setdefault(c["model"], {"calls": 0, "in": 0, "out": 0, "tot": 0, "cost": 0.0, "fb": 0})
        d["calls"] += 1; d["in"] += c.get("prompt_tokens") or 0; d["out"] += c.get("completion_tokens") or 0
        d["tot"] += c.get("total_tokens") or 0; d["cost"] += float(c.get("cost") or 0); d["fb"] += 1 if c.get("fallback_used") else 0
    calls = sum(d["calls"] for d in per.values()); tin = sum(d["in"] for d in per.values()); tout = sum(d["out"] for d in per.values())
    tot = sum(d["tot"] for d in per.values()); cost = sum(d["cost"] for d in per.values())
    n = u["requests"] or n_req
    rows = "\n".join(f"| OpenRouter | {m} | {d['calls']} | {d['in']} | {d['out']} | {d['tot']} | ${d['cost']:.4f} |" for m, d in sorted(per.items())) or "| none | none | 0 | 0 | 0 | 0 | $0.0000 |"
    return f"""# Token usage and cost

Final full-dataset run (`python code/main.py --mode {u['mode']}`, {n} requests) that produced the submitted `output.csv`.
Source: `code/evaluation/usage_raw.json` (usage fields returned by OpenRouter per call; nothing estimated by hand).

| Provider | Model | Model calls | Input tokens | Output tokens | Total tokens | Reported cost |
|---|---|---|---|---|---|---|
{rows}
| **Total** | | **{calls}** | **{tin}** | **{tout}** | **{tot}** | **${cost:.4f}** |

- Requests in run: {n}
- Average tokens per request: {tot / n:.0f} (average model calls per request: {calls / n:.1f})
- Estimated total cost: ${cost:.4f} (OpenRouter-reported `usage.cost`; all configured models are `:free` variants, priced at $0)
- Estimated cost per request: ${cost / n:.4f}
- Failed/retried attempts (HTTP or timeout errors, no tokens recorded): {len(u.get('failed_attempts', []))}
- Case outcome modes: {json.dumps(u.get('modes', {}))}  (`deterministic_fallback` = model unavailable, rule-based planner used, 0 tokens)
- Cached replays: cases re-read from the run cache reuse the usage recorded at their original model call, not new spend.
- Batched decision calls (up to {u.get('run', {}).get('batch_size', '-')} compatible cases per call) are charged to their cases in equal shares (`shared_by` in `usage_raw.json`); totals above are exact.
{run_section(u)}"""


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", default=os.path.join(ROOT, "dataset", "marketing_requests.csv"))
    ap.add_argument("--output", default=os.path.join(ROOT, "output.csv"))
    ap.add_argument("--traces", default=os.path.join(HERE, "agent_traces.json"))
    ap.add_argument("--report-dir", default=HERE)
    a = ap.parse_args(argv)
    global USAGE_PATH
    USAGE_PATH = os.path.join(os.path.dirname(os.path.abspath(a.traces)), "usage_raw.json")
    reqs = load_requests(a.requests)
    out = {r["case_id"]: r for r in csv.DictReader(open(a.output, encoding="utf8"))}
    tp = a.traces
    traces = json.load(open(tp, encoding="utf8")) if os.path.isfile(tp) else {}
    hdr = ["# Evaluation: one verdict per scored case", "",
           "Layer 1 (`main.py`): citations exist and are dated on/before `as_of`; budget, scope cap, ad limit, eligibility; funded ads have confirmed primary and passing secondary; comparison/test design complete.",
           "Layer 2 (`independent.py`, no shared code with the agent): re-derives the feasible set and metrics from raw sqlite; compares the plan with an independent optimum (Q1); verifies creative timestamps and quoted copy against records (I13/I14); checks comparison IDs, test-cost arithmetic (T1/T2), rationale dollar figures (R1) and that the model actually investigated with tools (A1-A5).",
           "Layer 0 (`validate_output.py`): file-level contract - header, 500 records in input order, UTF-8/LF, compact JSON arrays of objects, field schemas, budget reconciliation.",
           "FAIL = hard-constraint or evidence violation. WARN = soft finding (quality gap, untraceable figure, model fallback). PASS = nothing found. PASS means no check found a problem, not that the plan is optimal.", "",
           "| case_id | mode | verdict | findings |", "|---|---|---|---|"]
    counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
    lines = []
    file_errs = validate_output.validate_file(a.output, a.requests)
    if file_errs:
        print("FILE-LEVEL VALIDATION ERRORS:", file_errs[:5])
    for r in reqs:
        row = out.get(r["case_id"])
        tr = traces.get(r["case_id"])
        if row is None:
            v, why, mode = "FAIL", "missing from output.csv", "-"
        else:
            f, w, steps = check(r, row)
            f = f + ["schema: " + x for x in validate_output.validate_row(row, r)]
            try:
                parsed = {c: json.loads(row[c]) for c in row if c.endswith("_json")}
                parsed["rationale"], parsed["unallocated_budget_usd"] = row["rationale"], row["unallocated_budget_usd"]
                f2, w2, n2 = independent.audit(r, parsed, tr)
            except Exception as e:
                f2, w2, n2 = [f"independent audit crashed: {type(e).__name__}: {e}"], [], []
            f, w = f + f2, w + w2
            v = "FAIL" if f else ("WARN" if w else "PASS")
            why = "; ".join(f + w) if (f or w) else "all checks passed"
            mode = tr["mode"] if tr else "-"
        counts[v] += 1
        lines.append(f"| {r['case_id']} | {mode} | {v} | {why.replace('|', '/')} |")
    file_line = "\n**File-level validation:** " + ("PASS (header, record count, input order, encoding, JSON schemas)" if not file_errs else "FAIL: " + "; ".join(file_errs[:5])) + "\n"
    summary = file_line + f"\n**Summary:** {len(reqs)} cases, PASS={counts['PASS']}, WARN={counts['WARN']}, FAIL={counts['FAIL']}\n"
    open(os.path.join(a.report_dir, "evaluation.md"), "w", encoding="utf8", newline="\n").write("\n".join(hdr + lines) + "\n" + summary)
    open(os.path.join(a.report_dir, "usage_report.md"), "w", encoding="utf8", newline="\n").write(usage_report(len(reqs)))
    print(counts)


if __name__ == "__main__":
    main()
