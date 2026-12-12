"""Model-driven investigation + decision loop. The model chooses tools and the plan; Python verifies."""
import json, re
from agent_tools import CaseTools, TOOL_SPECS
from enforce import check_plan, min_outcomes
from planner import allocate, build_candidates, mmss, parse_ts

MAX_STEPS = 12
# Output-token ceilings. Reasoning tokens count against max_tokens on these models, and a truncated reply costs a whole extra request
# (the scarce resource on the free tier), so a decision ceiling is a safety limit, not a target. Measured on real runs at default effort:
# 1-case decision ~2.0k completion tokens (max 3.2k), 3-4 case batches 2.8k-4.1k (a 3-case batch hit the 4096 cap and was unusable).
# Actual generation is reduced by requesting low reasoning effort and a terse JSON schema, not by lowering the ceiling.
REASONING = "low"
CAP = 4096


def out_budget(n, boost=1.0):
    """max_tokens for a decision call over n cases: 3500 + 300*n (reaches the 4096 cap at n=2), x boost on retry, never above CAP."""
    return int(min(CAP, (3500 + 300 * n) * boost))


CHALLENGE_BUDGET = 3500
VISION_BUDGET = 1500

SYSTEM = """You are a marketing budget analyst deciding where a client's next dollars go. Work ONLY from tool results.
Process: (1) call get_brief and list_candidates; (2) investigate whatever could change the decision: get_comparisons for completed A/B results, get_ad_limit for signed terms or reservations, get_ad_creative / inspect_image / get_video_segments when the request involves creative, copy, image, video or a test; (3) draft allocations and call check_plan; (4) reply with the final JSON.
Rules: fund only eligible candidates with confirmed primary result and meets_secondary_limit=true; respect budget, scope caps, ad limits and any minimum-outcome rule; leave budget unallocated when evidence is thin. Optimise the request's objective (cost_per_outcome: lowest cost per confirmed outcome; max_confirmed_outcomes: most confirmed outcomes; net_value: highest net value using the signed unit values in the request). Do all arithmetic through tools; do not invent numbers, timestamps, image details or copy. For video, cite only segment timestamps returned by get_video_segments; to describe what a video shows, call inspect_image with timestamp_ms (one still frame; audio/motion are not observed, say so). Cite an image or frame detail only if inspect_image returned it.
Final reply = one JSON object, no prose:
{"allocations":[{"ad_id":"","scope_id":"","usd":0}],
"creative_recommendations":[{"ad_id":"","element":"","proposed_change":"","reference":"timestamp window, quoted copy line or image detail","source_id":"segment id or ad id"}],
"proposed_test":null or {"ad_id":"","arms":["",""],"varied":[""],"held_fixed":[""],"decision_rule":"which primary AND secondary result would change the plan"},
"rationale":"2-4 sentences on objective, budget, secondary limit, what a completed comparison showed, uncertainty",
"uncertainty":"what evidence is missing or pending"}
Use [] / null when nothing applies. Only propose a test or creative change when the request asks for one.
IMPORTANT: your last message must be ONLY the JSON object, never prose."""


def _json_from(text):
    if not text:
        return None
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    for cand in (t, t[t.find("{"): t.rfind("}") + 1] if "{" in t else ""):
        try:
            v = json.loads(cand)
            if isinstance(v, dict):
                return v
        except ValueError:
            pass
    return None


def _clip(x, n=1800):
    s = json.dumps(x, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[:n] + '..."'


def _converse(client, tools, msgs, trace, steps, tag):
    """Tool loop until the model returns a parseable final JSON. Returns (decision|None, err|None)."""
    for step in range(steps):
        last = step == steps - 1
        if step == steps - 3 and steps > 4:
            msgs.append({"role": "user", "content": "Tool budget nearly used. Call check_plan at most once more, then reply with the final JSON object."})
        resp = client.chat(msgs, tools=None if last else TOOL_SPECS, temperature=0.1, max_tokens=4096)
        m = resp["choices"][0]["message"]
        calls = m.get("tool_calls") or []
        if not calls:
            text = m.get("content") or ""
            decision = _json_from(text)
            trace.append({"phase": tag, "step": step, "model": resp.get("model"), "final": text[:2500]})
            msgs.append({"role": "assistant", "content": text})
            if decision is not None:
                return decision, None
            msgs.append({"role": "user", "content": "Reply with only the final JSON object described in the instructions."})
            if last:
                break
            continue
        msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
        for tc in calls:
            fn = tc.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = {}
            out = tools.run(fn.get("name", ""), args)
            trace.append({"phase": tag, "step": step, "model": resp.get("model"), "tool": fn.get("name"), "args": args, "result": _clip(out)})
            msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": _clip(out, 9000)})
    # last resort: force JSON mode, no tools
    import openrouter_client as orc
    d = None
    for mdl in (orc.PRIMARY_MODEL, orc.FALLBACK_MODEL):  # retry on the second model before giving up
        try:
            resp = client.chat(msgs, model=mdl, json_mode=True, temperature=0, max_tokens=4096, fallback=False)
        except Exception as e:
            trace.append({"phase": tag, "step": "forced_json", "model": mdl, "error": str(e)[:160]})
            continue
        text = resp["choices"][0]["message"].get("content") or ""
        trace.append({"phase": tag, "step": "forced_json", "model": resp.get("model"), "final": text[:2500]})
        d = _json_from(text)
        if d:
            break
    return d, (None if d else "unparseable final answer")


def challenge_text(req, cands, decision):
    """Deterministic critic: names feasible, better-ranked options the plan skipped. None if plan looks sound."""
    if req["objective"] == "net_value":
        return None
    feas, remaining, _ = check_plan(req, cands, [
        {"ad_id": a.get("ad_id") or a.get("ad_variant_id"), "scope_id": a.get("scope_id") or ((a.get("scope") or {}).get("scope_id") if isinstance(a.get("scope"), dict) else None),
         "usd": a.get("usd", a.get("allocation_usd"))} for a in (decision.get("allocations") or []) if isinstance(a, dict)])
    funded = {(c["ad_id"], c["scope_id"]) for c, _ in feas}
    need = min_outcomes(req["question"])
    used = {}
    for c, a in feas:
        used[c["scope_id"]] = used.get(c["scope_id"], 0) + a
    worse = max((c["cpo"] for c, _ in feas), default=None)
    out = []
    for c in cands:
        k = (c["ad_id"], c["scope_id"])
        if k in funded or c["scope"]["eligible"] != 1 or c["meets"] is not True or c["p_status"] != "confirmed" or c["cpo"] is None:
            continue
        if need and c["outcomes"] < need:
            continue
        cap = c["scope"]["max_spend_usd"]
        room = (cap - used.get(c["scope_id"], 0)) if cap is not None else float("inf")
        lim = c["ad_limit"]
        if lim is not None and lim["max_spend_usd"] is not None:
            room = min(room, lim["max_spend_usd"])
        if room < 1:
            continue
        better = req["objective"] == "cost_per_outcome" and worse is not None and c["cpo"] < worse - 1e-9
        idle = remaining >= 1
        if better or idle:
            out.append(f"{c['ad_id']}@{c['scope_id']} (eligible, confirmed, meets secondary limit, cost/outcome {c['cpo']:.4f}, {c['outcomes']} outcomes, room ${room:g})")
    if not out:
        return None
    return ("Review: your plan leaves these feasible options unfunded while " + (f"${remaining:g} of budget is unallocated" if remaining >= 1 else "funding a higher cost per outcome") + ": "
            + "; ".join(out[:6]) + ". Either revise the allocations (re-run check_plan) or keep your plan and state in 'rationale' the specific evidence from the request or tools that justifies excluding them. Reply with the final JSON.")


INV_SYSTEM = """You are a marketing budget analyst INVESTIGATING one client request before a decision is made. The brief summary and the engine-computed candidate table (eligibility, confirmed outcomes, cost per outcome, secondary rate, limits, all at the as_of cutoff) are already in the first message. Decide yourself which further evidence matters and fetch it with tools: get_comparisons (completed A/B results), get_ad_limit (signed terms/reservations), get_test_terms (priced test slots + deadline check), get_ad_creative / inspect_image / get_video_segments (when the request involves creative, copy, image, video or a test), check_plan (validate a draft). Skip tools that cannot change the decision. Use only tool results; never invent numbers, timestamps, image details or copy. For video: segment timestamps come from get_video_segments; visuals only from inspect_image with timestamp_ms (one still frame; audio/motion are not observed).
Finish with ONE JSON object and nothing else: {"findings":"the facts that decide this case, with ids and numbers from tool results (<=220 words)","draft_allocations":[{"ad_id":"","scope_id":"","usd":0}],"open_questions":"what is pending, missing or conflicting"}."""

DEC_SYSTEM = """You make final budget decisions for marketing requests. You receive 1-5 INDEPENDENT cases; each has its own request, constraints, evidence cutoff and candidate table. Decide every case independently using ONLY that case's own evidence; never carry facts, numbers or ads between cases.
Rules per case: fund only eligible candidates with confirmed primary result and meets_secondary_limit=true; respect budget, scope caps, ad limits and any minimum-outcome rule; leave budget unallocated when evidence is thin or the request's condition is not met. Optimise the case's objective (cost_per_outcome: lowest cost per confirmed outcome; max_confirmed_outcomes: most confirmed outcomes; net_value: highest net value using the signed unit values in the request). Amounts are whole USD. Python re-validates every number, so do not invent any.
Creative: recommend a change only when the request asks and cite only what the evidence contains (segment timestamps from video segment records, quoted ad copy, image/frame details from inspect_image observations). Propose a test only when asked: name arms, what varies, what is held fixed, and the primary AND secondary result that would change the plan.
Reply with ONE JSON object and nothing else:
{"decisions":{"<case_id>":{"allocations":[{"ad_id":"","scope_id":"","usd":0}],"creative_recommendations":[{"ad_id":"","element":"","proposed_change":"","reference":"","source_id":""}],"proposed_test":null,"rationale":"2-3 sentences","uncertainty":"one sentence"}}}
proposed_test, when present: {"ad_id":"","arms":["",""],"varied":[""],"held_fixed":[""],"decision_rule":""}. Be terse: rationale at most 2 sentences (<=50 words), uncertainty <=15 words, each proposed_change <=25 words, reference <=12 words, decision_rule <=30 words. No markdown, no prose outside the JSON, do not restate the request. Include every case_id."""


def header(req):
    return (f"case_id={req['case_id']} campaign={req['campaign_id']} as_of={req['as_of']} decision_deadline={req['decision_deadline']}\n"
            f"budget_usd={req['budget_usd']} objective={req['objective']} success_event={req['success_event']} "
            f"secondary={req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}% "
            f"outcome_value_usd={req['outcome_value_usd'] or 'n/a'} incentive_cost_usd={req['incentive_cost_usd'] or 'n/a'}\n"
            f"REQUEST: {req['question']}")


def investigate(client, store, req, cands):
    """Model-driven evidence gathering for ONE case. Returns inv dict (JSON-serialisable except 'tools')."""
    trace = []
    tools = CaseTools(store, req, cands, client)
    pre = tools.t_list_candidates()  # engine-precomputed, no model call needed
    brief = store.brief(req["campaign_id"])[:1500]
    trace.append({"phase": "prefetch", "tool": "list_candidates", "note": "python-precomputed table injected into the prompt", "n": len(pre["candidates"])})
    msgs = [{"role": "system", "content": INV_SYSTEM},
            {"role": "user", "content": header(req) + "\nBRIEF (truncated): " + brief + "\nCANDIDATES: " + _clip(pre, 7000)}]
    err, result = None, None
    try:
        result, err = _converse(client, tools, msgs, trace, 9, "investigate")
    except Exception as e:
        err = f"{type(e).__name__}: {str(e)[:200]}"
    ev = [{"tool": t["tool"], "args": t["args"], "result": t["result"][:1500]} for t in trace
          if t.get("tool") and t["tool"] not in ("list_candidates", "get_brief", "check_plan")]
    return {"trace": trace, "findings": (result or {}).get("findings"), "draft": (result or {}).get("draft_allocations") or [],
            "open_questions": (result or {}).get("open_questions"), "evidence": ev[:10], "err": err, "tools": tools,
            "tools_called": [n for n, _ in tools.called], "inspected": sorted(tools.inspected)}


def case_packet(req, cands, inv, store):
    pre = CaseTools(store, req, cands, None).t_list_candidates()
    return (f"### CASE {req['case_id']}\n{header(req)}\nCANDIDATES: {_clip(pre, 6000)}\n"
            f"INVESTIGATION FINDINGS: {inv.get('findings') or 'none recorded'}\nOPEN QUESTIONS: {inv.get('open_questions') or 'none'}\n"
            f"DRAFT: {_clip(inv.get('draft') or [], 600)}\nEVIDENCE: {_clip(inv.get('evidence') or [], 3500)}")


def decide_batch(client, packets, trace_sink=None, system=None, model=None, boost=1.0):
    """packets: [(case_id, packet_text)] all mutually compatible. Returns ({case_id: decision|None}, err).
    A reply cut off by the token ceiling (finish_reason=length) or missing JSON is reported as None for the affected cases
    (never silently accepted); the caller retries them smaller / with a higher ceiling."""
    msgs = [{"role": "system", "content": system or DEC_SYSTEM}, {"role": "user", "content": "\n\n".join(p for _, p in packets)}]
    out, err = {cid: None for cid, _ in packets}, None
    budget = out_budget(len(packets), boost)
    try:
        resp = client.chat(msgs, model=model, json_mode=True, temperature=0.1, max_tokens=budget, reasoning_effort=REASONING)
        text = resp["choices"][0]["message"].get("content") or ""
        fin = resp["choices"][0].get("finish_reason")
        if trace_sink is not None:
            trace_sink.append({"phase": "decide_batch", "cases": [c for c, _ in packets], "model": resp.get("model"), "chars": len(text), "max_tokens": budget,
                               "finish_reason": fin, "completion_tokens": (resp.get("usage") or {}).get("completion_tokens"), "final": text[:3000]})
        if fin == "length":
            return out, f"truncated at max_tokens={budget}"
        d = _json_from(text) or {}
        decs = d.get("decisions") if isinstance(d.get("decisions"), dict) else ({packets[0][0]: d} if len(packets) == 1 and ("allocations" in d or d.get("request_evidence")) else {})
        for cid in out:
            v = decs.get(cid)
            out[cid] = v if isinstance(v, dict) and ("allocations" in v or v.get("request_evidence")) else None
        if any(v is None for v in out.values()):
            err = "reply missing JSON for some cases"
    except Exception as e:
        err = f"{type(e).__name__}: {str(e)[:200]}"
    return out, err


# ---------------------------------------------------------------------------------------------
# Call-efficient path: batched triage -> model-requested evidence (executed locally) -> batched final decision.
# The model, not Python, chooses which extra evidence a case needs; Python only executes the requests and re-validates.
TRIAGE_SYSTEM = DEC_SYSTEM.replace("Reply with ONE JSON object and nothing else:", """If a case needs evidence you do not have yet, do NOT guess: return for that case {"request_evidence":[{"tool":"inspect_image|get_video_segments|get_ad_creative|get_ad_limit","args":{"ad_id":"","timestamp_ms":0,"scope_id":"","question":""}}],"why":"..."} instead of a decision (max 4 requests; inspect_image on a video needs timestamp_ms from segment data; each ad is analysed once and cached). Request evidence only when it could change the allocation, a creative claim, or a test design; otherwise decide now.
Reply with ONE JSON object and nothing else:""")
EVIDENCE_TOOLS = {"inspect_image", "get_video_segments", "get_ad_creative", "get_ad_limit"}


def prefetch_text(store, req, cands, tools):
    """Cheap local evidence put in front of the model up front: completed comparisons, priced test slots, limit terms."""
    parts = []
    cmp_ = tools.t_get_comparisons()
    if cmp_["comparisons"]:
        parts.append("COMPLETED COMPARISONS: " + _clip(cmp_, 2500))
    tt = tools.t_get_test_terms()
    if tt.get("options"):
        parts.append("TEST SLOT TERMS (engine-computed): " + _clip(tt, 1800))
    lim = []
    for c in cands:
        if c["ad_limit"] and c["scope"]["eligible"] == 1 and c["meets"] is True:
            r = tools.t_get_ad_limit(c["ad_id"], c["scope_id"]).get("limit") or {}
            lim.append({"id": f"{c['ad_id']}@{c['scope_id']}", "max_spend_usd": r.get("max_spend_usd"), "reason": (r.get("reason") or "")[:260]})
    if lim:
        parts.append("AD LIMIT TERMS: " + _clip(lim[:6], 1800))
    ads = []
    for a in sorted({c["ad_id"] for c in cands if c["scope"]["eligible"] == 1 and c["meets"] is True})[:6]:
        ad = store.ad(a) or {}
        mp = ad.get("media_path") or ""
        ads.append({"ad_id": a, "cta": ad.get("cta"), "media": "video" if mp.endswith((".mp4", ".mov", ".webm")) else ("image" if mp else "none"),
                    "copy": (ad.get("ad_copy") or "")[:160]})
    if ads:
        parts.append("ELIGIBLE ADS (creative metadata; images/video frames NOT yet inspected): " + _clip(ads, 1800))
    return "\n".join(parts)


def triage_packet(req, cands, store, tools):
    pre = tools.t_list_candidates()
    return (f"### CASE {req['case_id']}\n{header(req)}\nBRIEF: {store.brief(req['campaign_id'])[:1200]}\n"
            f"CANDIDATES: {_clip(pre, 6000)}\n{prefetch_text(store, req, cands, tools)}")


def run_requested_evidence(tools, decision, trace):
    """Execute the model's evidence requests locally. Returns text block for the second round."""
    out = []
    reqs = decision.get("request_evidence")
    reqs = reqs if isinstance(reqs, list) else ([reqs] if isinstance(reqs, dict) else [])
    for rq in reqs[:4]:
        if not isinstance(rq, dict) or rq.get("tool") not in EVIDENCE_TOOLS:
            continue
        args = {k: v for k, v in (rq.get("args") if isinstance(rq.get("args"), dict) else {}).items() if v not in (None, "")}
        if rq["tool"] == "inspect_image":
            args.setdefault("question", "describe")
            if "timestamp_ms" in args:
                try:
                    args["timestamp_ms"] = int(args["timestamp_ms"])
                except (TypeError, ValueError):
                    args.pop("timestamp_ms")
        res = tools.run(rq["tool"], args)
        trace.append({"phase": "evidence", "tool": rq["tool"], "args": args, "result": _clip(res, 1800)})
        out.append({"tool": rq["tool"], "args": args, "result": res})
    return "REQUESTED EVIDENCE RESULTS (final round: you must decide now): " + _clip(out, 5000) if out else ""


def challenge_round(client, req, cands, packet, decision, trace):
    ch = challenge_text(req, cands, decision)
    if not ch:
        return decision
    trace.append({"phase": "challenge", "text": ch})
    msgs = [{"role": "system", "content": DEC_SYSTEM}, {"role": "user", "content": packet},
            {"role": "assistant", "content": json.dumps({"decisions": {req["case_id"]: decision}}, ensure_ascii=False)},
            {"role": "user", "content": ch + " Reply with the same JSON shape for this one case."}]
    try:
        resp = client.chat(msgs, json_mode=True, temperature=0.1, max_tokens=CHALLENGE_BUDGET, reasoning_effort=REASONING)
        text = resp["choices"][0]["message"].get("content") or ""
        trace.append({"phase": "challenge", "model": resp.get("model"), "final": text[:2000], "finish_reason": resp["choices"][0].get("finish_reason")})
        if resp["choices"][0].get("finish_reason") == "length":
            trace.append({"phase": "challenge", "note": "revision truncated; original decision kept"})
            return decision
        d = _json_from(text) or {}
        v = (d.get("decisions") or {}).get(req["case_id"]) if isinstance(d.get("decisions"), dict) else d
        if isinstance(v, dict) and "allocations" in v:
            return v
    except Exception as e:
        trace.append({"phase": "challenge", "error": str(e)[:160]})
    return decision


def investigate_and_decide(client, store, req, cands=None):
    """Solo path (investigate -> decide -> challenge -> finalize). Never raises."""
    cands = cands if cands is not None else build_candidates(store, req, [])
    inv = investigate(client, store, req, cands)
    trace = list(inv["trace"])
    packet = case_packet(req, cands, inv, store)
    decs, err = decide_batch(client, [(req["case_id"], packet)], trace)
    decision = decs[req["case_id"]]
    if decision is not None:
        decision = challenge_round(client, req, cands, packet, decision, trace)
    return finalize(store, req, cands, inv["tools"], decision, trace, err or inv["err"])


def finalize(store, req, cands, tools, decision, trace, err):
    """Deterministic post-processing of a model decision (also used when replaying a cached decision)."""
    notes = []
    if decision is None:
        base = allocate(req, cands, store, [])
        notes.append(f"model decision unavailable ({err or 'unparseable final answer'}); deterministic planner used")
        return {"mode": "deterministic_fallback", "cands": cands, "alloc": base[0], "remaining": base[1], "decision": None,
                "trace": trace, "notes": notes, "tools_called": [n for n, _ in tools.called], "tools": tools, "err": err}
    props = []
    for a in decision.get("allocations") or []:
        if isinstance(a, dict):
            sc = a.get("scope_id") or (a["scope"].get("scope_id") if isinstance(a.get("scope"), dict) else None)
            props.append({"ad_id": a.get("ad_id") or a.get("ad_variant_id"), "scope_id": sc, "usd": a.get("usd", a.get("allocation_usd"))})
    alloc, remaining, enf = check_plan(req, cands, props)
    notes += enf
    if not tools.called and not trace_has_tools(trace):
        notes.append("model made no tool calls")
    return {"mode": "model", "cands": cands, "alloc": alloc, "remaining": remaining, "decision": decision,
            "trace": trace, "notes": notes, "tools_called": [n for n, _ in tools.called], "tools": tools, "err": err}


def trace_has_tools(trace):
    return any("tool" in t for t in trace)


def vet_creatives(decision, tools, store, req):
    """Keep only model creative claims that are verifiable against records or tool calls actually made."""
    out, dropped = [], []
    for r in (decision or {}).get("creative_recommendations") or []:
        if not isinstance(r, dict) or not r.get("proposed_change"):
            continue
        ad_id = r.get("ad_id")
        ad = store.ad(ad_id) if ad_id else None
        if ad_id and (not ad or ad_id not in tools.ad_ids):
            dropped.append(f"{ad_id}: not a campaign ad"); continue
        el, ref = str(r.get("element") or ""), str(r.get("reference") or "")
        src = r.get("source_id")
        if re.search(r"video|opening|segment|timestamp", el + ref, re.I) and re.search(r"\d\d:\d\d", ref):
            ok = False
            for c in tools.cands:
                if c["ad_id"] != ad_id:
                    continue
                for d in c["deliveries"]:
                    for s in store.segments(d, req["as_of"]):
                        if {s["segment_start_ms"], s["segment_end_ms"]} & set(parse_ts(ref)):
                            ok = True; src = src if src == s["segment_report_id"] else s["segment_report_id"]
            if not ok:
                dropped.append(f"{ad_id}: timestamp {ref} not in segment records"); continue
        elif re.search(r"image|photo|visual|picture", el, re.I):
            if ad_id not in tools.inspected:
                dropped.append(f"{ad_id}: image claim without inspect_image result"); continue
            src = src or ad_id
        elif ad and ad["ad_copy"] and ref and re.search(r"copy|headline|cta|line|text", el, re.I):
            q = ref.strip(" \"'.")[:60].lower()
            if q and q not in (ad["ad_copy"] or "").lower() and q not in (ad["cta"] or "").lower():
                dropped.append(f"{ad_id}: quoted copy not found in ad copy"); continue
            src = ad_id
        else:
            src = src or ad_id
        out.append({"ad_variant_id": ad_id, "element": el, "proposed_change": str(r["proposed_change"])[:600],
                    "reference": ref[:300], "source_id": src})
    return out, dropped
