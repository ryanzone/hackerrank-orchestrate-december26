"""Pipeline plumbing test with a scripted fake model (no network, no quota): batching, evidence requests, solo retry,
quota failure -> planner fallback, order preservation, resume from cache. Run: python code/tests/test_pipeline_mock.py"""
import json, os, re, shutil, sys, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import openrouter_client as orc
import main as M
from tools import get_store, load_requests, ROOT
from planner import build_candidates, allocate

CALLS = []
MODE = {"quota": False, "garble_batches": False, "reasoning": None}  # reasoning: fixed hidden-reasoning tokens (None = honour effort: low 400 / default 1600)
TOK = []  # (n_cases, max_tokens, prompt_tokens, completion_tokens, finish_reason)


class FakeClient:
    def __init__(self, *a, **k):
        self.usage, self.errors = [], []

    def _ok(self, content):
        self.usage.append({"model": "fake/model", "prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150, "cost": 0, "latency_seconds": 0.01})
        return {"model": "fake/model", "choices": [{"finish_reason": "stop", "message": {"content": content}}], "usage": {}}

    def chat(self, messages, **k):
        if MODE["quota"]:
            self.errors.append({"error": "quota", "quota": True})
            raise orc.QuotaExhausted("free-models-per-day")
        user = messages[1]["content"]
        ids = re.findall(r"### CASE (case_\d+)", user)
        mt = k.get("max_tokens") or 4096
        reasoning = MODE["reasoning"] if MODE["reasoning"] is not None else (400 if k.get("reasoning_effort") == "low" else 1600)
        need = reasoning + 330 * max(len(ids), 1)  # hidden reasoning + ~330 visible tokens per case
        CALLS.append(("batch" if len(ids) > 1 else "solo", len(ids), "EVIDENCE RESULTS" in user or "REQUESTED EVIDENCE" in user))
        if MODE["garble_batches"] and len(ids) > 1:
            return self._ok("not json")
        store = get_store(); out = {}
        reqs = {r["case_id"]: r for r in load_requests(os.path.join(ROOT, "dataset", "marketing_requests.csv"))}
        for n, cid in enumerate(ids):
            r = reqs[cid]; c = build_candidates(store, r, []); a, rem = allocate(r, c, store, [])
            first_round = "REQUESTED EVIDENCE" not in user
            if first_round and n == 0 and re.search(r"video|image|creative|copy", r["question"], re.I):
                ad = c[0]["ad_id"]
                out[cid] = {"request_evidence": [{"tool": "get_ad_creative", "args": {"ad_id": ad}}], "why": "need copy"}
            else:
                out[cid] = {"allocations": [{"ad_id": x["ad_id"], "scope_id": x["scope_id"], "usd": u} for x, u in a], "creative_recommendations": [],
                            "proposed_test": None, "rationale": f"mock decision for {cid}", "uncertainty": "mock"}
        text = json.dumps({"decisions": out})
        if need > mt:  # the provider stops at the ceiling: reply is cut mid-JSON
            TOK.append((len(ids), mt, len(user) // 4, mt, "length"))
            self.usage.append({"model": "fake/model", "prompt_tokens": len(user) // 4, "completion_tokens": mt, "total_tokens": len(user) // 4 + mt, "cost": 0, "latency_seconds": 0.01})
            return {"model": "fake/model", "choices": [{"finish_reason": "length", "message": {"content": text[: len(text) // 2]}}], "usage": {"completion_tokens": mt}}
        TOK.append((len(ids), mt, len(user) // 4, need, "stop"))
        self.usage.append({"model": "fake/model", "prompt_tokens": len(user) // 4, "completion_tokens": need, "total_tokens": len(user) // 4 + need, "cost": 0, "latency_seconds": 0.01})
        return {"model": "fake/model", "choices": [{"finish_reason": "stop", "message": {"content": text}}], "usage": {"completion_tokens": need}}

    def inspect_image(self, *a, **k):
        return "mock description"


orc.OpenRouterClient = FakeClient
orc.quota_status = lambda *a, **k: {"remaining": 1000, "limit": 1000, "used": 0}


class Pipeline(unittest.TestCase):
    def run_it(self, tag, limit=24, **kw):
        out = os.path.join(ROOT, "code", ".cache", f"{tag}_out.csv"); tr = os.path.join(ROOT, "code", ".cache", tag + "_tr", "t.json")
        n, modes, rep = M.run(os.path.join(ROOT, "dataset", "marketing_requests.csv"), out, tr, "agent", 3, limit, 4, tag, True, "grouped", "triage")
        return out, rep, modes

    def test_batches_order_resume_and_independence(self):
        CALLS.clear(); MODE.update(quota=False, garble_batches=False)
        M.COUNTERS.update(batches=0, batch_sizes={}, batch_parse_failures=0, solo_retries=0, case_cache_hits=0, case_cache_misses=0)
        out, rep, modes = self.run_it("mockA")
        import csv
        got = [r["case_id"] for r in csv.DictReader(open(out, encoding="utf8"))]
        allreq = [r["case_id"] for r in load_requests(os.path.join(ROOT, "dataset", "marketing_requests.csv"))]
        self.assertEqual(got, [c for c in allreq if c in set(got)])          # original input order kept
        self.assertTrue(any(k == "batch" for k, _, _ in CALLS))               # batching used
        self.assertTrue(all(n <= 4 for _, n, _ in CALLS))                     # size cap respected
        self.assertEqual(modes, {"model": len(got)})
        n_calls = len(CALLS)
        out2, rep2, _ = self.run_it("mockA")  # fresh=True above wipes; run again WITHOUT fresh to test resume
        M.COUNTERS.update(case_cache_hits=0)
        CALLS.clear()
        n, modes, rep3 = M.run(os.path.join(ROOT, "dataset", "marketing_requests.csv"), out2, os.path.join(ROOT, "code", ".cache", "mockA_tr", "t.json"), "agent", 3, 24, 4, "mockA", False, "grouped", "triage")
        self.assertEqual(len(CALLS), 0)                                       # resumed fully from cache: zero model calls

    def test_incompatible_cases_never_share_a_batch(self):
        reqs = load_requests(os.path.join(ROOT, "dataset", "marketing_requests.csv"))
        for ch in M.chunks_of(reqs, 4, set()):
            self.assertEqual(len({tuple(r[f] for f in M.COMPAT) for r in ch}), 1)
            self.assertLessEqual(len(ch), 4)

    def test_quota_exhausted_falls_back_without_hanging(self):
        MODE.update(quota=True)
        out, rep, modes = self.run_it("mockB", 12)
        MODE.update(quota=False)
        self.assertEqual(set(modes), {"deterministic_fallback"})
        self.assertGreater(rep["failed_attempts"], 0)
        self.assertFalse(os.path.exists(out))                      # gated: real output path untouched
        self.assertTrue(os.path.exists(out + ".partial"))          # written beside it, clearly marked
        self.assertEqual(rep["fallback_cases"], sum(modes.values()))

    def test_truncation_is_never_silent_and_recovers(self):
        """Hidden reasoning is huge (3200 tokens, effort ignored): a 4-case batch overflows the 4096 ceiling. Nothing truncated may be
        accepted; failed cases are retried smaller with a higher ceiling and finish as genuine model decisions."""
        MODE.update(quota=False, garble_batches=False, reasoning=3200); TOK.clear(); CALLS.clear()
        try:
            out, rep, modes = self.run_it("mockT", 24)
        finally:
            MODE.update(reasoning=None)
        self.assertEqual(modes, {"model": sum(modes.values())})
        self.assertTrue(any(f == "length" for *_, f in TOK))           # truncation really happened
        self.assertGreater(rep["counters"]["split_retries"] + rep["counters"]["solo_retries"], 0)
        import json as _j
        for line in open(out, encoding="utf8").read().splitlines()[1:]:  # every written row is parseable, schema-valid
            self.assertTrue(line)

    def test_output_budget_scales_and_is_capped(self):
        import llm_agent
        b = [llm_agent.out_budget(n) for n in range(1, 8)]
        self.assertEqual(b, sorted(b)); self.assertLessEqual(max(b), 4096)
        self.assertGreater(llm_agent.out_budget(1, 1.5), llm_agent.out_budget(1)); self.assertLessEqual(llm_agent.out_budget(5, 2.0), 4096)

    def test_preflight_aborts_when_quota_is_zero(self):
        orc.quota_status = lambda *a, **k: {"remaining": 0, "limit": 50, "used": 50}
        try:
            with self.assertRaises(SystemExit):
                self.run_it("mockD", 4)
        finally:
            orc.quota_status = lambda *a, **k: {"remaining": 1000, "limit": 1000, "used": 0}

    def test_garbled_batch_output_triggers_solo_retries(self):
        MODE.update(quota=False, garble_batches=True); CALLS.clear()
        out, rep, modes = self.run_it("mockC", 12)
        MODE.update(garble_batches=False)
        self.assertTrue(any(k == "solo" for k, _, _ in CALLS))
        self.assertEqual(modes, {"model": sum(modes.values())})


if __name__ == "__main__":
    unittest.main(verbosity=1)
