"""Tool layer exposed to the investigation model. Every tool is bound to one case and its as_of cutoff;
the model cannot widen the cutoff. Numbers come from SQL + deterministic Python, never from the model."""
import hashlib, json, os, threading
from enforce import check_plan, key, min_outcomes
VISION_BUDGET = 1500
from planner import mmss, num
from tools import DS, ROOT

CACHE = os.path.join(ROOT, "code", ".cache", "vision")
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")
STD_PROMPT = ("Describe only what is literally visible: people, products/objects, background and setting, on-screen text (quote it exactly, e.g. headline, offer, CTA), "
              "layout and colours. Do not infer intent or performance. If something is unreadable, say so.")

SCHEMAS = [
    {"name": "get_brief", "description": "Campaign brief: goal, audience, qualifying outcome, budget, deadline.", "parameters": {"type": "object", "properties": {}}},
    {"name": "list_candidates", "description": "Every campaign ad x scope pair with eligibility, scope cap, spend, confirmed outcomes, cost per outcome, secondary rate, whether the secondary limit is met, and ad-specific spend limit. Computed by the deterministic engine at the as_of cutoff.", "parameters": {"type": "object", "properties": {}}},
    {"name": "get_ad_creative", "description": "Ad copy, CTA and media type/path for an ad.", "parameters": {"type": "object", "properties": {"ad_id": {"type": "string"}}, "required": ["ad_id"]}},
    {"name": "inspect_image", "description": "Get a literal visual description (cached once per ad/frame; your question is only for your own reference) of an ad's image, or about ONE frame of its video when timestamp_ms is given (a segment start/end from get_video_segments). Frames show visuals only, not audio or motion. Returns inspected:false when media or frame cannot be read; never guess content.", "parameters": {"type": "object", "properties": {"ad_id": {"type": "string"}, "question": {"type": "string"}, "timestamp_ms": {"type": "integer"}}, "required": ["ad_id", "question"]}},
    {"name": "get_video_segments", "description": "Timestamped segment metrics (playbacks at start/end, CTA clicks) for an ad's video deliveries. Timestamps are from the start of the original video.", "parameters": {"type": "object", "properties": {"ad_id": {"type": "string"}}, "required": ["ad_id"]}},
    {"name": "get_comparisons", "description": "Completed A/B comparisons visible at as_of that involve this case's deliveries: arms, changed element, held-fixed, per-arm spend/outcomes/secondary.", "parameters": {"type": "object", "properties": {}}},
    {"name": "get_ad_limit", "description": "Full ad-specific limit record(s) incl. reason text (may contain signed contribution or reservation terms).", "parameters": {"type": "object", "properties": {"ad_id": {"type": "string"}, "scope_id": {"type": "string"}}, "required": ["ad_id", "scope_id"]}},
    {"name": "get_test_terms", "description": "Signed A/B test slot terms visible at as_of, already priced and checked against the request's result deadline by the deterministic engine: per option cost, required/available users per arm, delivery days, result date, fits_deadline. Use when the request asks about a test, its cost, or its timing.", "parameters": {"type": "object", "properties": {}}},
    {"name": "check_plan", "description": "Validate a draft allocation against budget, eligibility, scope caps, ad limits, confirmed primary and secondary limit. Returns the feasible version and notes. Call before finalising.", "parameters": {"type": "object", "properties": {"allocations": {"type": "array", "items": {"type": "object", "properties": {"ad_id": {"type": "string"}, "scope_id": {"type": "string"}, "usd": {"type": "number"}}, "required": ["ad_id", "scope_id", "usd"]}}}, "required": ["allocations"]}},
]
TOOL_SPECS = [{"type": "function", "function": s} for s in SCHEMAS]


_KL, _KL_GUARD = {}, threading.Lock()


def _keylock(k):
    with _KL_GUARD:
        return _KL.setdefault(k, threading.Lock())


class CaseTools:
    def __init__(self, store, req, cands, client):
        self.store, self.req, self.cands, self.client = store, req, cands, client
        self.called, self.inspected, self.frames = [], set(), set()
        self.seg_ids, self.ad_ids = set(), {c["ad_id"] for c in cands}

    def run(self, name, args):
        self.called.append((name, args))
        fn = getattr(self, "t_" + name, None)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            return fn(**(args or {}))
        except TypeError as e:
            return {"error": f"bad arguments: {e}"}
        except Exception as e:  # tool failure must not crash the case
            return {"error": f"tool failed: {type(e).__name__}: {e}"}

    def t_get_brief(self):
        t = self.store.brief(self.req["campaign_id"])
        return {"brief": t[:3500] or "not found"}

    def t_list_candidates(self):
        rows = []
        for c in self.cands:
            s, lim = c["scope"], c["ad_limit"]
            rows.append({
                "id": key(c), "region": s["region"] or s["country"], "audience": s["audience"], "platform": s["platform"],
                "channel": s["channel"], "language": s["language"], "age_band": s["age_band"], "eligible": s["eligible"] == 1,
                "scope_cap_usd": s["max_spend_usd"], "spend_usd": num(c["spend"]), "impressions": c["impressions"], "clicks": c["clicks"],
                "qualifying_outcomes": c["outcomes"] if c["p_status"] == "confirmed" else None, "primary_status": c["p_status"],
                "cost_per_outcome": round(c["cpo"], 4) if c["cpo"] is not None else None,
                "secondary_pct": round(c["s_val"], 4) if c["s_val"] is not None else None, "secondary_status": c["s_status"],
                "meets_secondary_limit": c["meets"], "ad_limit_usd": lim["max_spend_usd"] if lim else None})
        return {"secondary_metric": self.req["secondary_metric"], "limit": f"{self.req['secondary_operator']} {self.req['secondary_limit_pct']}%",
                "budget_usd": self.req["budget_usd"], "min_confirmed_outcomes_required": min_outcomes(self.req["question"]), "candidates": rows}

    def _ad(self, ad_id):
        if ad_id not in self.ad_ids:
            return None
        return self.store.ad(ad_id)

    def t_get_ad_creative(self, ad_id):
        ad = self._ad(ad_id)
        if not ad:
            return {"error": "not a campaign ad for this case"}
        mp = ad["media_path"] or ""
        return {"ad_id": ad_id, "ad_copy": ad["ad_copy"], "cta": ad["cta"], "media_path": mp,
                "media_type": "video" if mp.lower().endswith((".mp4", ".mov", ".webm")) else ("image" if mp.lower().endswith(IMG_EXT) else "none")}

    def _frame(self, ad_id, path, ms):
        """Extract one frame (cv2, optional dependency) to a cached, downscaled JPEG. Returns (path|None, reason)."""
        try:
            import cv2
        except ImportError:
            return None, "opencv not installed; video frames unavailable"
        out = os.path.join(CACHE, f"frame_{ad_id}_{ms}.jpg")
        if os.path.isfile(out):
            return out, None
        cap = cv2.VideoCapture(path)
        try:
            if not cap.isOpened():
                return None, "video could not be opened"
            cap.set(cv2.CAP_PROP_POS_MSEC, ms)
            ok, img = cap.read()
            if not ok or img is None:
                return None, f"no frame at {ms} ms"
            h, w = img.shape[:2]
            s = 768 / max(h, w)
            if s < 1:
                img = cv2.resize(img, (int(w * s), int(h * s)))
            cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 70])
            return out, None
        finally:
            cap.release()

    def t_inspect_image(self, ad_id, question, timestamp_ms=None):
        with _keylock((ad_id, timestamp_ms)):  # concurrent cases never analyse the same creative twice
            return self._inspect_image_impl(ad_id, question, timestamp_ms)

    def _inspect_image_impl(self, ad_id, question, timestamp_ms=None):
        ad = self._ad(ad_id)
        if not ad:
            return {"error": "not a campaign ad for this case"}
        mp = ad["media_path"] or ""
        path = os.path.join(DS, mp)
        if not os.path.isfile(path):
            return {"inspected": False, "reason": "media file missing"}
        os.makedirs(CACHE, exist_ok=True)
        is_video = mp.lower().endswith((".mp4", ".mov", ".webm"))
        if is_video:
            if timestamp_ms is None:
                return {"inspected": False, "reason": "media is a video: pass timestamp_ms (a segment boundary from get_video_segments)"}
            if len(self.frames) >= 3 and (ad_id, int(timestamp_ms)) not in self.frames:
                return {"inspected": False, "reason": "frame budget (3 per case) used"}
            path, why = self._frame(ad_id, path, int(timestamp_ms))
            if path is None:
                return {"inspected": False, "reason": why}
        elif not mp.lower().endswith(IMG_EXT):
            return {"inspected": False, "reason": "unsupported media type"}
        key_ = f"{ad_id}|{timestamp_ms}"  # one analysis per unique creative (and frame): the question does not change the cached description
        cf = os.path.join(CACHE, hashlib.sha1(key_.encode()).hexdigest() + ".json")
        if os.path.isfile(cf):
            out = json.load(open(cf, encoding="utf8"))
            out["cached"] = True
            self.store.note("creative_analysis", True)
        else:
            self.store.note("creative_analysis", False)
            try:
                text = self.client.inspect_image(STD_PROMPT, path, max_tokens=VISION_BUDGET, fallback=False, reasoning_effort="low")
            except Exception as e:
                return {"inspected": False, "reason": f"vision model failed: {str(e)[:120]}"}
            out = {"inspected": True, "ad_id": ad_id, "media_path": mp, "observation": (text or "").strip()[:1500]}
            if is_video:
                out["frame_at"] = f"{mmss(int(timestamp_ms))}"
                out["note"] = "single still frame; audio and motion not observed"
            if not out["observation"]:
                return {"inspected": False, "reason": "vision model returned no content"}
            json.dump(out, open(cf, "w", encoding="utf8"))
        self.inspected.add(ad_id)
        if is_video:
            self.frames.add((ad_id, int(timestamp_ms)))
        return out

    def t_get_video_segments(self, ad_id):
        if ad_id not in self.ad_ids:
            return {"error": "not a campaign ad for this case"}
        out = []
        for c in self.cands:
            if c["ad_id"] != ad_id:
                continue
            for d in c["deliveries"]:
                for s in self.store.segments(d, self.req["as_of"]):
                    self.seg_ids.add(s["segment_report_id"])
                    out.append({"segment_id": s["segment_report_id"], "delivery_id": d, "scope_id": c["scope_id"],
                                "window": f"{mmss(s['segment_start_ms'])}-{mmss(s['segment_end_ms'])}",
                                "start_ms": s["segment_start_ms"], "end_ms": s["segment_end_ms"],
                                "playbacks_at_start": s["playbacks_at_start"], "playbacks_at_end": s["playbacks_at_end"],
                                "cta_clicks": s["cta_clicks"]})
        return {"ad_id": ad_id, "segments": out[:40], "note": "none reported" if not out else "video frames are not visible to the model"}

    def t_get_comparisons(self):
        as_of = self.req["as_of"]
        bydel = {d: c for c in self.cands for d in c["deliveries"]}
        res = []
        for cid, rows in self.store.comparisons_for(list(bydel), as_of).items():
            arms = {}
            for r in rows:
                arms.setdefault(r["arm_id"], []).append(r["delivery_id"])
            arm_out = {}
            for a, ds in arms.items():
                cs = [bydel[d] for d in ds if d in bydel]
                sp = sum(c["spend"] for c in cs)
                pend = any(c["p_status"] != "confirmed" for c in cs)
                n = sum(c["outcomes"] for c in cs)
                sn, sd = sum(c["sec_num"] for c in cs), sum(c["sec_den"] for c in cs)
                arm_out[a] = {"deliveries": ds, "ads": sorted({c["ad_id"] for c in cs}), "spend_usd": num(sp),
                              "outcomes": None if pend else n, "cost_per_outcome": None if pend or not n else round(sp / n, 4),
                              "secondary_pct": round(sn / sd * 100, 4) if sd and not any(c["s_status"] == "pending" for c in cs) else None,
                              "secondary_status": "pending" if any(c["s_status"] == "pending" for c in cs) else ("confirmed" if sd else "unavailable"),
                              "meets_limit": all(c["meets"] is True for c in cs) if cs else None}
            res.append({"comparison_id": cid, "changed_element": rows[0]["changed_element"], "held_fixed": rows[0]["held_fixed"],
                        "assignment_method": rows[0]["assignment_method"], "arms": arm_out})
        return {"comparisons": res}

    def t_get_test_terms(self):
        import deadline as dl
        committed = sum(a for _, a in check_plan(self.req, self.cands, [])[0])
        ev = dl.evaluate(self.store, self.req, [c["scope_id"] for c in self.cands], float(self.req["budget_usd"]))
        if not ev:
            return {"terms": None, "note": "no signed test-slot timing terms visible at as_of"}
        return {"source": ev["limit_id"], "request_deadline": ev["deadline"], "options": ev["options"],
                "note": "fits_budget_option compares to the FULL budget here; the final comparison uses budget left after your rollout allocations."}

    def t_get_ad_limit(self, ad_id, scope_id):
        lim = self.store.ad_limit(scope_id, ad_id, self.req["as_of"])
        return {"limit": lim} if lim else {"limit": None}

    def t_check_plan(self, allocations):
        feas, rem, notes = check_plan(self.req, self.cands, allocations)
        return {"feasible_allocations": [{"ad_id": c["ad_id"], "scope_id": c["scope_id"], "usd": a} for c, a in feas],
                "unallocated_usd": rem, "notes": notes}
