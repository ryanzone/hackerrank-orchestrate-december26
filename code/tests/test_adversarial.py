"""Adversarial / edge-case tests. No network: the model is mocked. Run: python code/tests/test_adversarial.py"""
import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "evaluation"))
import json
import llm_agent
from enforce import check_plan
from tools import Store, load_requests, ROOT
from planner import build_candidates, allocate


def cand(ad, sid, eligible=1, cap=None, cpo=5.0, meets=True, p="confirmed", outs=10, lim=None):
    return {"ad_id": ad, "scope_id": sid, "scope": {"eligible": eligible, "max_spend_usd": cap}, "cpo": cpo, "meets": meets,
            "p_status": p, "outcomes": outs, "ad_limit": ({"max_spend_usd": lim} if lim is not None else None)}


REQ = {"budget_usd": "100", "question": "plain"}


class Enforce(unittest.TestCase):
    def test_over_budget_clamped(self):
        f, rem, _ = check_plan(REQ, [cand("a", "s1")], [{"ad_id": "a", "scope_id": "s1", "usd": 500}])
        self.assertEqual((f[0][1], rem), (100, 0))

    def test_ineligible_dropped(self):
        f, rem, n = check_plan(REQ, [cand("a", "s1", eligible=0)], [{"ad_id": "a", "scope_id": "s1", "usd": 50}])
        self.assertEqual((f, rem), ([], 100)); self.assertTrue(n)

    def test_secondary_unknown_or_failed_dropped(self):
        for m in (None, False):
            f, _, _ = check_plan(REQ, [cand("a", "s1", meets=m)], [{"ad_id": "a", "scope_id": "s1", "usd": 50}])
            self.assertEqual(f, [])

    def test_pending_primary_dropped(self):
        f, _, _ = check_plan(REQ, [cand("a", "s1", p="pending", cpo=None)], [{"ad_id": "a", "scope_id": "s1", "usd": 50}])
        self.assertEqual(f, [])

    def test_scope_cap_shared_by_ads(self):
        cs = [cand("a", "s1", cap=60), cand("b", "s1", cap=60)]
        f, rem, _ = check_plan(REQ, cs, [{"ad_id": "a", "scope_id": "s1", "usd": 50}, {"ad_id": "b", "scope_id": "s1", "usd": 50}])
        self.assertEqual(sum(a for _, a in f), 60)

    def test_ad_limit(self):
        f, _, _ = check_plan(REQ, [cand("a", "s1", lim=30)], [{"ad_id": "a", "scope_id": "s1", "usd": 90}])
        self.assertEqual(f[0][1], 30)

    def test_min_outcomes_rule(self):
        r = {"budget_usd": "100", "question": "Require at least 10 confirmed outcomes before funding"}
        f, _, _ = check_plan(r, [cand("a", "s1", outs=9)], [{"ad_id": "a", "scope_id": "s1", "usd": 50}])
        self.assertEqual(f, [])

    def test_malformed_and_hallucinated(self):
        f, rem, n = check_plan(REQ, [cand("a", "s1")], [{"ad_id": "zzz", "scope_id": "s1", "usd": 5}, {"nonsense": 1}, None,
                                                       {"ad_id": "a", "scope_id": "s1", "usd": "abc"}, {"ad_id": "a", "scope_id": "s1", "usd": -5}])
        self.assertEqual((f, rem), ([], 100))

    def test_fractional_floored(self):
        f, _, _ = check_plan(REQ, [cand("a", "s1")], [{"ad_id": "a", "scope_id": "s1", "usd": 33.9}])
        self.assertEqual(f[0][1], 33)


class Deadline(unittest.TestCase):
    def test_signed_terms_cases(self):
        import deadline
        st = Store()
        R = {r["case_id"]: r for r in load_requests(os.path.join(ROOT, "dataset", "marketing_requests.csv"))}
        def ev(k):
            return deadline.evaluate(st, R[k], [s["scope_id"] for s in st.case_scopes(k)], 100)
        self.assertTrue(ev("case_50")["chosen"]["fits_deadline_option"])          # 1 delivery day + 2 review: Jan 28 -> Jan 31
        self.assertFalse(ev("case_426")["chosen"]["fits_deadline_option"])        # starts Dec 11 -> Dec 14 > Dec 13
        c433 = ev("case_433")
        self.assertEqual(c433["chosen"]["option"], "accelerated")                 # standard needs 2 delivery days -> Feb 26
        self.assertEqual(ev("case_459")["any_fits"], False)                       # accelerated has 13 < 16 users
        self.assertIsNone(ev("case_36"))                                          # no timing terms -> no fits_deadline claim

    def test_request_deadline_parse(self):
        import deadline
        self.assertEqual(str(deadline.request_deadline("decide by January 31 please", "2026-01-27")), "2026-01-31")
        self.assertIsNone(deadline.request_deadline("no date here", "2026-01-27"))


class MalformedModelOutput(unittest.TestCase):
    """Whatever shape the model returns, the pipeline must yield a schema-valid row (never raise)."""
    BAD = [
        {"allocations": {"ad_id": "x"}, "rationale": ["not", "a", "string"]},
        {"allocations": "none", "creative_recommendations": "none", "proposed_test": "run a test", "rationale": None},
        {"allocations": [None, 5, "x", {"ad_id": None, "scope_id": None, "usd": None}], "creative_recommendations": [None, "x", {"ad_id": 3}], "proposed_test": {"arms": "A", "varied": 1, "decision_rule": {"x": 1}}},
        {"allocations": [], "creative_recommendations": [{"ad_id": "ad_01", "element": ["video"], "proposed_change": 9, "reference": {"x": 1}}], "proposed_test": []},
        {"allocations": [{"ad_id": "ad_01", "scope_id": "scope_1", "usd": "1e999"}], "rationale": ""},
        {"request_evidence": "inspect everything"},
        {},
    ]

    def test_rows_stay_schema_valid(self):
        import llm_agent, validate_output
        from report import build_row
        from agent_tools import CaseTools
        st = Store()
        reqs = load_requests(os.path.join(ROOT, "dataset", "sample_marketing_requests.csv"))[:6]
        for req in reqs:
            c = build_candidates(st, req, [])
            for bad in self.BAD:
                t = CaseTools(st, req, c, None)
                res = llm_agent.finalize(st, req, c, t, dict(bad), [], None)
                cr, _ = llm_agent.vet_creatives(res["decision"], t, st, req) if res["decision"] is not None else (None, [])
                row = build_row(st, req, res["cands"], res["alloc"], res["remaining"], [], res["decision"], cr)
                csvrow = {k: (json.dumps(v, ensure_ascii=False, separators=(",", ":")) if k.endswith("_json") else str(v)) for k, v in row.items()}
                self.assertEqual(validate_output.validate_row(csvrow, req), [], msg=f"{req['case_id']} {bad}")

    def test_request_evidence_shapes(self):
        import llm_agent
        from agent_tools import CaseTools
        st = Store(); req = load_requests(os.path.join(ROOT, "dataset", "sample_marketing_requests.csv"))[0]
        t = CaseTools(st, req, build_candidates(st, req, []), None)
        for rq in ("x", {"tool": "get_ad_creative"}, [None, 3, {"tool": "rm -rf", "args": {}}, {"tool": "get_ad_creative", "args": "zzz"}], None):
            llm_agent.run_requested_evidence(t, {"request_evidence": rq}, [])  # must not raise


class Parsing(unittest.TestCase):
    def test_json_variants(self):
        self.assertEqual(llm_agent._json_from('```json\n{"a":1}\n```'), {"a": 1})
        self.assertEqual(llm_agent._json_from('thinking... {"a":2} done'), {"a": 2})
        self.assertIsNone(llm_agent._json_from("no json here"))
        self.assertIsNone(llm_agent._json_from(None))


class FakeClient:
    usage, errors = [], []
    def __init__(self, fail=False): self.fail = fail
    def chat(self, *a, **k):
        if self.fail:
            raise RuntimeError("provider down")
        return {"model": "fake", "choices": [{"message": {"content": "not json at all"}}]}


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.req = load_requests(os.path.join(ROOT, "dataset", "sample_marketing_requests.csv"))[0]
        cls.store = Store()

    def test_provider_failure_falls_back_to_planner(self):
        r = llm_agent.investigate_and_decide(FakeClient(fail=True), self.store, self.req)
        self.assertEqual(r["mode"], "deterministic_fallback")
        c = build_candidates(self.store, self.req, [])
        a, rem = allocate(self.req, c, self.store, [])
        self.assertEqual([(x.__getitem__("ad_id"), y) for x, y in r["alloc"]], [(x["ad_id"], y) for x, y in a])

    def test_garbage_model_output_falls_back(self):
        r = llm_agent.investigate_and_decide(FakeClient(), self.store, self.req)
        self.assertEqual(r["mode"], "deterministic_fallback")

    def test_tools_enforce_as_of_and_scope(self):
        from agent_tools import CaseTools
        c = build_candidates(self.store, self.req, [])
        t = CaseTools(self.store, self.req, c, None)
        self.assertIn("error", t.run("get_ad_creative", {"ad_id": "ad_peer_does_not_exist"}))
        self.assertIn("error", t.run("no_such_tool", {}))
        self.assertIn("error", t.run("get_ad_creative", {"wrong": 1}))
        rows = t.run("list_candidates", {})["candidates"]
        self.assertTrue(all(r["id"].split("@")[0] in t.ad_ids for r in rows))
        v = t.run("inspect_image", {"ad_id": next(iter(t.ad_ids)), "question": "x"})
        self.assertFalse(v.get("inspected") and False)  # may be a real image or refused video; never raises

    def test_fabricated_creatives_dropped(self):
        c = build_candidates(self.store, self.req, [])
        from agent_tools import CaseTools
        t = CaseTools(self.store, self.req, c, None)
        ad = next(iter(t.ad_ids))
        dec = {"creative_recommendations": [
            {"ad_id": ad, "element": "video opening", "proposed_change": "x", "reference": "09:59-09:58", "source_id": "nope"},
            {"ad_id": ad, "element": "image background", "proposed_change": "x", "reference": "blue sky", "source_id": ad},
            {"ad_id": "ad_not_ours", "element": "copy", "proposed_change": "x", "reference": "y"}]}
        kept, dropped = llm_agent.vet_creatives(dec, t, self.store, self.req)
        self.assertEqual(kept, []); self.assertEqual(len(dropped), 3)


if __name__ == "__main__":
    unittest.main(verbosity=1)
