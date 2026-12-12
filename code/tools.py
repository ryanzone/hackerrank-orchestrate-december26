"""Retrieval layer. All sqlite tables are loaded ONCE into in-memory indexes (process-wide singleton via get_store());
every query honours the as_of cutoff. Derived lookups are memoised and hit/miss counters feed the run report.
Raw read-only connections are kept (self.outc, self.sec, ...) for the evaluator's citation lookups."""
import csv, os, re, sqlite3, threading
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = os.path.join(ROOT, "dataset")


def _db(name):
    c = sqlite3.connect(os.path.join(DS, name), check_same_thread=False)
    c.row_factory = sqlite3.Row
    return c


def _all(conn, table):
    return [dict(r) for r in conn.execute(f"select * from {table}")]


class Store:
    def __init__(self):
        self.scopes = _db("case_scopes.sqlite")
        self.deliv = _db("delivery_report.sqlite")
        self.outc = _db("outcome_reports.sqlite")
        self.sec = _db("secondary_reports.sqlite")
        self.limits = _db("ad_limits.sqlite")
        self.ads = _db("ads.sqlite")
        self.ab = _db("ab_tests.sqlite")
        self.vid = _db("video_segment_metrics.sqlite")
        self.stats = defaultdict(lambda: [0, 0])  # name -> [hits, misses]
        self._lock = threading.Lock()
        self._memo = {}
        # ---- one-time load + indexing -------------------------------------
        self._scopes_by_case = defaultdict(list)
        for r in _all(self.scopes, "case_scopes"):
            if r["case_id"] is not None:
                self._scopes_by_case[r["case_id"]].append(r)
        self._deliv_by_scope = defaultdict(list)
        for r in _all(self.deliv, "delivery_report"):
            self._deliv_by_scope[r["scope_id"]].append(r)
        self._outc = defaultdict(list)
        for r in _all(self.outc, "outcome_reports"):
            self._outc[(r["delivery_id"], r["event"])].append(r)
        for v in self._outc.values():
            v.sort(key=lambda r: (r["reported_on"], r["report_id"]), reverse=True)
        self._sec = defaultdict(list)
        for r in _all(self.sec, "secondary_reports"):
            self._sec[(r["delivery_id"], r["metric"])].append(r)
        for v in self._sec.values():
            v.sort(key=lambda r: (r["reported_on"], r["report_id"]), reverse=True)
        self._limits = defaultdict(list)
        self._limits_by_scope = defaultdict(list)
        for r in _all(self.limits, "ad_limits"):
            self._limits[(r["scope_id"], r["ad_id"])].append(r)
            self._limits_by_scope[r["scope_id"]].append(r)
        for v in list(self._limits.values()) + list(self._limits_by_scope.values()):
            v.sort(key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"]), reverse=True)
        self._ads = {r["ad_id"]: r for r in _all(self.ads, "ads")}
        self._ab_by_cmp = defaultdict(list)
        self._ab_by_del = defaultdict(list)
        for r in _all(self.ab, "ab_tests"):
            self._ab_by_cmp[r["comparison_id"]].append(r)
            self._ab_by_del[r["delivery_id"]].append(r)
        for v in self._ab_by_cmp.values():
            v.sort(key=lambda r: (r["arm_id"], r["delivery_id"]))
        self._seg = defaultdict(list)
        for r in _all(self.vid, "video_segment_metrics"):
            self._seg[r["delivery_id"]].append(r)
        for v in self._seg.values():
            v.sort(key=lambda r: r["segment_start_ms"])
        d = os.path.join(DS, "campaign_briefs")
        self._briefs = {f: open(os.path.join(d, f), encoding="utf8").read() for f in sorted(os.listdir(d))}

    # ---- memo helper ---------------------------------------------------------
    def memo(self, name, key, fn):
        k = (name, key)
        with self._lock:
            if k in self._memo:
                self.stats[name][0] += 1
                return self._memo[k]
            self.stats[name][1] += 1
        v = fn()
        with self._lock:
            self._memo[k] = v
        return v

    def cache_report(self):
        with self._lock:
            return {k: {"hits": h, "misses": m, "hit_rate": round(h / (h + m), 4) if h + m else None} for k, (h, m) in sorted(self.stats.items())}

    def note(self, name, hit):
        with self._lock:
            self.stats[name][0 if hit else 1] += 1

    # ---- brief -------------------------------------------------------------
    def brief(self, campaign_id):
        return self.memo("brief", campaign_id, lambda: next((t for t in self._briefs.values() if f"`{campaign_id}`" in t), ""))

    # ---- scopes / ads --------------------------------------------------------
    def case_scopes(self, case_id):
        return [dict(r) for r in self._scopes_by_case.get(case_id, [])]

    def ad(self, ad_id):
        r = self._ads.get(ad_id)
        return dict(r) if r else None

    def deliveries(self, scope_ids, as_of):
        rows = [r for s in scope_ids for r in self._deliv_by_scope.get(s, []) if r["delivery_date"] <= as_of]
        return [dict(r) for r in sorted(rows, key=lambda r: r["delivery_id"])]

    # ---- reports (latest visible at as_of) -----------------------------------
    def outcome(self, delivery_id, event, as_of):
        def f():
            for r in self._outc.get((delivery_id, event), []):
                if r["reported_on"] <= as_of:
                    return dict(r)
            return None
        return self.memo("outcome", (delivery_id, event, as_of), f)

    def secondary(self, delivery_id, metric, as_of):
        def f():
            for r in self._sec.get((delivery_id, metric), []):
                if r["reported_on"] <= as_of:
                    return dict(r)
            return None
        return self.memo("secondary", (delivery_id, metric, as_of), f)

    def ad_limit(self, scope_id, ad_id, as_of):
        def f():
            for r in self._limits.get((scope_id, ad_id), []):
                if r["effective_on"] <= as_of and r["reported_on"] <= as_of:
                    return dict(r)
            return None
        return self.memo("ad_limit", (scope_id, ad_id, as_of), f)

    def limits_for_scopes(self, scope_ids, as_of):
        """All limit records visible at as_of for the scopes, newest first (used for signed test-slot terms)."""
        rows = [r for s in scope_ids for r in self._limits_by_scope.get(s, []) if r["effective_on"] <= as_of and r["reported_on"] <= as_of]
        return [dict(r) for r in sorted(rows, key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"]), reverse=True)]

    # ---- comparisons / creatives ---------------------------------------------
    def comparisons_for(self, delivery_ids, as_of):
        cids = []
        for d in delivery_ids:
            for r in self._ab_by_del.get(d, []):
                if r["reported_on"] <= as_of and r["comparison_id"] not in cids:
                    cids.append(r["comparison_id"])
        return {c: [dict(r) for r in self._ab_by_cmp[c]] for c in sorted(cids)}

    def segments(self, delivery_id, as_of):
        return [dict(r) for r in self._seg.get(delivery_id, []) if r["reported_on"] <= as_of]


_STORE = None
_STORE_LOCK = threading.Lock()


def get_store():
    """Process-wide read-only singleton: databases are loaded once."""
    global _STORE
    with _STORE_LOCK:
        if _STORE is None:
            _STORE = Store()
        return _STORE


def load_requests(path):
    return list(csv.DictReader(open(path, encoding="utf8", newline="")))
