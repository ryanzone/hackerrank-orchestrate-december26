"""Run the campaign agent over marketing_requests.csv and write output.csv (repo root).

Usage: python code/main.py [--mode agent|deterministic] [--workers N] [--batch N] [--limit N] [--tag NAME]
                           [--requests PATH] [--out PATH] [--trace PATH] [--fresh]

Pipeline (agent mode):
  1. databases are loaded once (tools.get_store) and every case's evidence is precomputed once (candidate table);
  2. each case is INVESTIGATED by the model with tools (per case, cached under code/.cache/<tag>/inv);
  3. DECISIONS are made by the model in batches of up to --batch cases that share campaign, as_of, objective,
     success event and secondary metric/operator/limit (never mixed cutoffs or constraints); each case gets its own output;
  4. Python re-validates every plan (enforce.check_plan), a critic may challenge it once, rows are built from records.
Incremental: finished cases live in code/.cache/<tag>/cases; failures are not cached, so a rerun retries only those.
"""
import argparse, csv, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools import get_store, load_requests, ROOT
from planner import build_candidates, allocate
from report import build_row

COLS = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
        "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]
BATCH_DEFAULT = 4  # context is not binding (~1.5k prompt tokens/case vs >=262k context) and batch 5 yields the same chunks as 4 under strict compatibility (largest compatible group is 6, split 3+3)
COMPAT = ("campaign_id", "as_of", "objective", "success_event", "secondary_metric", "secondary_operator", "secondary_limit_pct")
LOCK = threading.Lock()
COUNTERS = {"batches": 0, "batch_sizes": {}, "batch_parse_failures": 0, "solo_retries": 0, "case_cache_hits": 0, "case_cache_misses": 0, "inv_cache_hits": 0}


def bump(k, n=1):
    with LOCK:
        COUNTERS[k] = COUNTERS.get(k, 0) + n


def _jl(path):
    return json.load(open(path, encoding="utf8")) if os.path.isfile(path) else None


def _dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w", encoding="utf8"), ensure_ascii=False)
    os.replace(tmp, path)


def deterministic_case(req, cands, store):
    trace = []
    alloc, remaining = allocate(req, cands, store, trace)
    row = build_row(store, req, cands, alloc, remaining, trace)
    return {"row": row, "mode": "deterministic", "trace": trace, "usage": [], "errors": [], "notes": [], "tools_called": [], "wall_s": 0.0}


def fallback_case(req, cands, store, why, usage=(), errors=(), trace=()):
    out = deterministic_case(req, cands, store)
    out.update(mode="deterministic_fallback", usage=list(usage), errors=list(errors), trace=list(trace) + [{"phase": "fallback", "why": why}])
    out["notes"].append(f"model decision unavailable ({why}); deterministic planner used")
    return out


def share(usage, n, idx):
    """Split one batched call's usage across its n cases so totals stay exact."""
    out = []
    for u in usage:
        v = dict(u, shared_by=n)
        for f in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if u.get(f) is not None:
                v[f] = u[f] // n + (u[f] % n if idx == 0 else 0)
        if u.get("cost") is not None:
            v["cost"] = float(u["cost"]) / n
        out.append(v)
    return out


def run_chunk(chunk, ctx):
    """chunk: list of requests with identical compat key. Returns {case_id: result}."""
    import llm_agent
    from openrouter_client import OpenRouterClient
    store, cdir, cands_of = ctx["store"], ctx["cdir"], ctx["cands"]
    results, pending = {}, []
    t_chunk = time.time()
    for req in chunk:
        cid = req["case_id"]
        cands = cands_of[cid]
        store.note("evidence", True)
        done = _jl(os.path.join(cdir, "cases", cid + ".json"))
        if done:
            bump("case_cache_hits")
            results[cid] = replay(req, cands, store, done)
            continue
        bump("case_cache_misses")
        inv = _jl(os.path.join(cdir, "inv", cid + ".json"))
        if inv and not inv.get("err"):
            bump("inv_cache_hits")
            tools = llm_agent.CaseTools(store, req, cands, None)
            tools.inspected = set(inv["inspected"]); tools.called = [(n, {}) for n in inv["tools_called"]]
            inv["tools"] = tools
        else:
            client = OpenRouterClient()
            t0 = time.time()
            try:
                inv = llm_agent.investigate(client, store, req, cands)
            except Exception as e:
                inv = {"trace": [], "findings": None, "draft": [], "open_questions": None, "evidence": [], "err": f"{type(e).__name__}: {e}",
                       "tools": llm_agent.CaseTools(store, req, cands, client), "tools_called": [], "inspected": []}
            inv.update(usage=client.usage, errors=client.errors, wall_s=round(time.time() - t0, 2))
            if not inv["err"]:
                _dump(os.path.join(cdir, "inv", cid + ".json"), {k: v for k, v in inv.items() if k != "tools"})
        pending.append((req, cands, inv))
    # ---- batched decisions -------------------------------------------------------
    if pending:
        packets = [(r["case_id"], llm_agent.case_packet(r, c, inv, store)) for r, c, inv in pending]
        bclient, btrace = OpenRouterClient(), []
        decs, err = llm_agent.decide_batch(bclient, packets, btrace)
        bump("batches"); COUNTERS["batch_sizes"][len(packets)] = COUNTERS["batch_sizes"].get(len(packets), 0) + 1
        bu, be = list(bclient.usage), list(bclient.errors)
        if any(v is None for v in decs.values()):
            bump("batch_parse_failures")
        for k, (req, cands, inv) in enumerate(pending):
            cid = req["case_id"]
            usage = list(inv.get("usage", [])) + share(bu, len(pending), k)
            errors = list(inv.get("errors", [])) + (be if k == 0 else [])
            trace = list(inv["trace"]) + [dict(t, case_id=cid) for t in btrace]
            decision, packet = decs[cid], dict(packets)[cid]
            if decision is None and len(pending) > 1:  # solo retry keeps per-case quality when the batch output was unusable
                bump("solo_retries")
                c2 = OpenRouterClient()
                d2, err2 = llm_agent.decide_batch(c2, [(cid, packet)], trace)
                decision, usage, errors = d2[cid], usage + c2.usage, errors + c2.errors
                err = err2 or err
            cc = OpenRouterClient()
            if decision is not None:
                decision = llm_agent.challenge_round(cc, req, cands, packet, decision, trace)
            usage, errors = usage + cc.usage, errors + cc.errors
            if decision is None:
                results[cid] = fallback_case(req, cands, store, err or inv.get("err") or "unparseable decision", usage, errors, trace)
                continue
            raw = {"decision": decision, "trace": trace, "inspected": inv["inspected"], "tools_called": inv["tools_called"],
                   "usage": usage, "errors": errors, "wall_s": round(inv.get("wall_s", 0) + (time.time() - t_chunk) / len(chunk), 2),
                   "findings": inv.get("findings")}
            _dump(os.path.join(cdir, "cases", cid + ".json"), raw)
            results[cid] = replay(req, cands, store, raw)
    return results


def run_chunk_triage(chunk, ctx):
    """Call-efficient path: ONE batched triage call per chunk, model-requested evidence executed locally,
    ONE batched final call for the cases that asked for more evidence, then per-case critic challenge (only if flagged)."""
    import llm_agent
    from openrouter_client import OpenRouterClient
    store, cdir, cands_of = ctx["store"], ctx["cdir"], ctx["cands"]
    results, todo = {}, []
    t_chunk = time.time()
    for req in chunk:
        cid = req["case_id"]
        store.note("evidence", True)
        done = _jl(os.path.join(cdir, "cases", cid + ".json"))
        if done:
            bump("case_cache_hits")
            results[cid] = replay(req, cands_of[cid], store, done)
        else:
            bump("case_cache_misses"); todo.append(req)
    if not todo:
        return results
    vclient = OpenRouterClient()  # vision calls (cached per ad/frame) are charged to the chunk
    tools = {r["case_id"]: llm_agent.CaseTools(store, r, cands_of[r["case_id"]], vclient) for r in todo}
    traces = {r["case_id"]: [] for r in todo}
    usage = {r["case_id"]: [] for r in todo}
    errors = {r["case_id"]: [] for r in todo}
    pk1 = {r["case_id"]: llm_agent.triage_packet(r, cands_of[r["case_id"]], store, tools[r["case_id"]]) for r in todo}

    def batched(ids, packets, system, phase):
        """Batched decision with safe truncation recovery: attempt 0 = whole batch; attempt 1 = failed cases in halves with a 1.5x token
        ceiling; attempt 2 = each still-failing case solo on the second model with a 2x ceiling. Returns ({cid: decision|None}, err)."""
        import openrouter_client as orc
        decs, err, groups = {i: None for i in ids}, None, [list(ids)]
        for attempt in range(3):
            nxt = []
            for g in groups:
                if orc._QUOTA_HIT.is_set():
                    break
                c = OpenRouterClient(); tr = []
                res, e = llm_agent.decide_batch(c, [(i, packets[i]) for i in g], tr, system,
                                                model=orc.FALLBACK_MODEL if attempt == 2 else None, boost=1.0 + 0.5 * attempt)
                err = e or err
                bump("batches"); COUNTERS["batch_sizes"][len(g)] = COUNTERS["batch_sizes"].get(len(g), 0) + 1
                if attempt:
                    bump("solo_retries" if len(g) == 1 else "split_retries")
                used = list(c.usage)
                for k, i in enumerate(g):
                    usage[i] += share(used, len(g), k); traces[i] += [dict(t, case_id=i, round=phase, attempt=attempt) for t in tr]
                    if k == 0: errors[i] += list(c.errors)
                    if res[i] is not None:
                        decs[i] = res[i]
                if any(res[i] is None for i in g):
                    bump("batch_parse_failures")
                    miss = [i for i in g if res[i] is None]
                    h = (len(miss) + 1) // 2
                    nxt += [miss[:h], miss[h:]] if attempt == 0 and len(miss) > 1 else [[i] for i in miss]
            groups = nxt
            if not groups:
                break
        return decs, err
    ids = [r["case_id"] for r in todo]
    decs, err = batched(ids, pk1, llm_agent.TRIAGE_SYSTEM, "triage")
    final, need, pk2 = {}, [], {}
    for i in ids:
        d = decs[i]
        if d and d.get("request_evidence") and not d.get("allocations"):
            txt = llm_agent.run_requested_evidence(tools[i], d, traces[i])
            pk2[i] = pk1[i] + "\n" + (txt or "No executable evidence request was understood; decide now from the evidence above.")
            need.append(i)
        else:
            final[i] = d
    if need:
        d2, err2 = batched(need, pk2, llm_agent.DEC_SYSTEM, "final")
        for i in need:
            final[i] = d2[i]
        err = err2 or err
    vu = list(vclient.usage)
    for k, i in enumerate(need):  # vision usage shared across the cases that asked for evidence
        usage[i] += share(vu, len(need), k)
    if need:
        errors[need[0]] += vclient.errors
    for r in todo:
      cid = r["case_id"]; cands = cands_of[cid]
      try:  # one case failing post-processing must not lose its chunk-mates
        decision = final.get(cid)
        cc = OpenRouterClient()
        if decision is not None:
            decision = llm_agent.challenge_round(cc, r, cands, pk2.get(cid, pk1[cid]), decision, traces[cid])
        usage[cid] += cc.usage; errors[cid] += cc.errors
        if decision is None:
            results[cid] = fallback_case(r, cands, store, err or "unparseable decision", usage[cid], errors[cid], traces[cid])
            continue
        pre = ["list_candidates(prefetch)", "get_comparisons(prefetch)", "get_test_terms(prefetch)", "get_ad_limit(prefetch)", "ad_metadata(prefetch)"]
        raw = {"decision": decision, "trace": traces[cid] + [{"phase": "prefetch", "tools": pre}], "inspected": sorted(tools[cid].inspected),
               "tools_called": [n for n, _ in tools[cid].called], "usage": usage[cid], "errors": errors[cid],
               "wall_s": round((time.time() - t_chunk) / len(chunk), 2), "triage": True}
        _dump(os.path.join(cdir, "cases", cid + ".json"), raw)
        results[cid] = replay(r, cands, store, raw)
      except Exception as ex:
        results[cid] = fallback_case(r, cands, store, f"post-processing {type(ex).__name__}: {str(ex)[:120]}", usage[cid], errors[cid], traces[cid])
    return results


def replay(req, cands, store, raw):
    """Deterministic post-processing of a stored model decision (used for fresh and cached cases alike)."""
    import llm_agent
    tools = llm_agent.CaseTools(store, req, cands, None)
    tools.inspected = set(raw["inspected"])
    tools.called = [(n, {}) for n in raw["tools_called"]]
    res = llm_agent.finalize(store, req, cands, tools, raw["decision"], raw["trace"], raw.get("err"))
    notes = list(res["notes"])
    creatives = None
    if res["decision"] is not None:
        creatives, dropped = llm_agent.vet_creatives(res["decision"], tools, store, req)
        notes += [f"creative dropped: {d}" for d in dropped]
    row = build_row(store, req, res["cands"], res["alloc"], res["remaining"], [], res["decision"], creatives)
    called = list(raw["tools_called"])
    for t in raw["trace"]:
        if t.get("phase") == "prefetch":
            called = (t.get("tools") or ["list_candidates(prefetch)"]) + called
    return {"row": row, "mode": res["mode"], "trace": raw["trace"], "usage": raw["usage"], "errors": raw["errors"], "notes": notes,
            "tools_called": called, "wall_s": raw.get("wall_s", 0.0)}


def chunks_of(reqs, size, done_ids):
    """Group by compatibility key (never mixing cutoffs/constraints), then split into chunks of <= size."""
    groups, order = {}, []
    for r in reqs:
        k = tuple(r[f] for f in COMPAT)
        if k not in groups:
            groups[k] = []; order.append(k)
        groups[k].append(r)
    out = []
    for k in order:
        todo = [r for r in groups[k] if r["case_id"] not in done_ids]
        cached = [r for r in groups[k] if r["case_id"] in done_ids]
        out += [[r] for r in cached]  # cached cases need no model call
        n = len(todo)
        parts = max(1, -(-n // size)) if n else 0  # balanced chunk sizes (e.g. 6 -> 3+3, not 5+1)
        for p in range(parts):
            out.append(todo[p::parts])
    return out


def select_grouped(reqs, n):
    """Functional-test subset: whole compatibility groups (size>=3) so batching is exercised; original order kept."""
    groups = {}
    for r in reqs:
        groups.setdefault(tuple(r[f] for f in COMPAT), []).append(r)
    pick, ids = [], set()
    for g in sorted(groups.values(), key=len, reverse=True):
        if len(g) >= 3 and len(ids) + len(g) <= n:
            ids |= {r["case_id"] for r in g}
    return [r for r in reqs if r["case_id"] in ids]


def run(requests_path, out_path, trace_path, mode="agent", workers=4, limit=None, batch=BATCH_DEFAULT, tag="main", fresh=False, select="first", investigation="triage", allow_fallback=False, ignore_quota=False):
    store = get_store()
    quota0 = None
    if mode == "agent":
        import openrouter_client as orc
        quota0 = orc.quota_status()
        print("OpenRouter free-model quota before run:", quota0, flush=True)
        if quota0 and quota0.get("remaining") is not None and quota0["remaining"] <= 0 and not ignore_quota:
            raise SystemExit("Free-model daily quota is exhausted (remaining 0). Nothing was run. Retry after the reset, add credits, "
                             "or pass --ignore-quota to run anyway (cases will fall back and nothing is cached for them).")
    reqs = load_requests(requests_path)
    reqs = select_grouped(reqs, limit) if select == "grouped" else reqs[:limit]
    cdir = os.path.join(ROOT, "code", ".cache", tag)
    if fresh and os.path.isdir(cdir):
        import shutil
        shutil.rmtree(cdir)
    t0 = time.time()
    cands = {r["case_id"]: build_candidates(store, r, []) for r in reqs}  # evidence precomputed once per case
    for _ in reqs:
        store.note("evidence", False)
    ctx = {"store": store, "cdir": cdir, "cands": cands}
    results, done, errs = {}, [0], []
    if mode == "deterministic":
        for r in reqs:
            results[r["case_id"]] = deterministic_case(r, cands[r["case_id"]], store)
    else:
        done_ids = {r["case_id"] for r in reqs if os.path.isfile(os.path.join(cdir, "cases", r["case_id"] + ".json"))}
        chunks = chunks_of(reqs, batch, done_ids)

        def work(chunk):
            try:
                res = (run_chunk_triage if investigation == "triage" else run_chunk)(chunk, ctx)
            except Exception as e:  # never lose a case: planner fallback, retryable on rerun (not cached)
                res = {r["case_id"]: fallback_case(r, cands[r["case_id"]], store, f"{type(e).__name__}: {str(e)[:150]}") for r in chunk}
            with LOCK:
                done[0] += len(chunk)
                print(f"  {done[0]}/{len(reqs)} ({time.time() - t0:.0f}s)", flush=True)
            return res
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(work, chunks):
                results.update(res)
    ordered = [results[r["case_id"]] for r in reqs]  # preserves the original input order
    n_fb = sum(1 for r in ordered if r["mode"] == "deterministic_fallback")
    gated = mode == "agent" and not allow_fallback and n_fb > 0
    target = out_path + ".partial" if gated else out_path  # a run with model failures never overwrites the real output.csv
    tmp = target + ".tmp"
    with open(tmp, "w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLS)
        for r in ordered:
            row = r["row"]
            w.writerow([json.dumps(row[c], ensure_ascii=False, separators=(",", ":")) if c.endswith("_json") else row[c] for c in COLS])
    os.replace(tmp, target)
    if gated:
        print(f"!! {n_fb} case(s) fell back to the rule-based planner (model unavailable/unusable). Wrote {target} instead of {out_path}; "
              f"rerun the same command later to retry only those cases (successes are cached), or pass --allow-fallback.", flush=True)
    elapsed = time.time() - t0
    os.makedirs(os.path.dirname(trace_path), exist_ok=True)
    traces = {q["case_id"]: {"mode": r["mode"], "tools_called": r["tools_called"], "notes": r["notes"], "trace": r["trace"],
                             "model_calls": len(r["usage"]), "wall_s": r["wall_s"], "row": r["row"]} for q, r in zip(reqs, ordered)}
    with open(trace_path, "w", encoding="utf8") as f:
        json.dump(traces, f, ensure_ascii=False, default=str)
    usage = [dict(u, case_id=q["case_id"]) for q, r in zip(reqs, ordered) for u in r["usage"]]
    errors = [dict(e, case_id=q["case_id"]) for q, r in zip(reqs, ordered) for e in r["errors"]]
    modes = {m: sum(1 for r in ordered if r["mode"] == m) for m in {r["mode"] for r in ordered}}
    cache = store.cache_report()
    run_report = {"tag": tag, "mode": mode, "requests": len(reqs), "workers": workers, "batch_size": batch, "investigation": investigation, "elapsed_s_this_invocation": round(elapsed, 1),
                  "avg_s_per_case_this_invocation": round(elapsed / max(len(reqs), 1), 2), "modes": modes, "counters": COUNTERS, "quota_before": quota0, "fallback_cases": n_fb, "output_written_to": target, "cache": cache,
                  "case_cache_hit_rate": round(COUNTERS["case_cache_hits"] / max(len(reqs), 1), 4), "failed_attempts": len(errors),
                  "model_latency_s": {"sum": round(sum(u.get("latency_seconds") or 0 for u in usage), 1),
                                      "mean": round(sum(u.get("latency_seconds") or 0 for u in usage) / max(len(usage), 1), 2)},
                  "wall_s_recorded_per_case_sum": round(sum(r["wall_s"] for r in ordered), 1)}
    base = os.path.dirname(trace_path)
    with open(os.path.join(base, "usage_raw.json"), "w", encoding="utf8") as f:
        json.dump({"mode": mode, "requests": len(reqs), "calls": usage, "failed_attempts": errors, "modes": modes, "run": run_report}, f)
    with open(os.path.join(base, f"run_report_{tag}.json"), "w", encoding="utf8") as f:
        json.dump(run_report, f, indent=1)
    return len(ordered), modes, run_report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", default=os.path.join(ROOT, "dataset", "marketing_requests.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "output.csv"))
    ap.add_argument("--trace", default=os.path.join(ROOT, "code", "evaluation", "agent_traces.json"))
    ap.add_argument("--mode", default="agent", choices=["agent", "deterministic"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=BATCH_DEFAULT, help="max compatible cases per decision call (3-5 recommended)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--select", default="first", choices=["first", "grouped"], help="grouped: pick whole compatible groups up to --limit")
    ap.add_argument("--investigation", default="triage", choices=["triage", "loop"], help="triage: batched, model requests evidence (few calls); loop: per-case tool loop (many calls)")
    ap.add_argument("--allow-fallback", action="store_true", help="write output.csv even if some cases used the rule-based fallback")
    ap.add_argument("--ignore-quota", action="store_true", help="run even when the free-model quota reads 0")
    ap.add_argument("--tag", default="main", help="cache namespace under code/.cache/")
    ap.add_argument("--fresh", action="store_true", help="delete this tag's cache first (cold run)")
    a = ap.parse_args()
    n, modes, rep = run(a.requests, a.out, a.trace, a.mode, a.workers, a.limit, a.batch, a.tag, a.fresh, a.select, a.investigation, a.allow_fallback, a.ignore_quota)
    print("rows written:", n, "modes:", modes)
    print(json.dumps({k: rep[k] for k in ("elapsed_s_this_invocation", "avg_s_per_case_this_invocation", "case_cache_hit_rate", "failed_attempts", "counters")}))
