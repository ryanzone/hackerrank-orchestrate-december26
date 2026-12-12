"""Strict, writer-independent validation of output.csv against the published contract
(problem_statement.md#required-output, dataset/output_json.md, SUBMISSION.md#output-csv).
Usage: python code/evaluation/validate_output.py [--output PATH] [--requests PATH]   (exit 1 on any error)"""
import argparse, csv, json, math, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json", "creative_recommendations_json",
          "comparisons_json", "evidence_refs_json", "rationale"]
STATUS = {"confirmed", "pending", "unavailable", "partial_window", "projected"}
OPS = {"<=", ">=", "<", ">"}


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_row(row, req):
    """Returns list of error strings for one parsed CSV row (dict) and its request (dict or None)."""
    e = []
    J = {}
    for c in HEADER:
        if c.endswith("_json"):
            raw = row.get(c, "")
            try:
                v = json.loads(raw)
            except ValueError as ex:
                e.append(f"{c}: invalid JSON ({ex})"); continue
            if not isinstance(v, list) or not all(isinstance(o, dict) for o in v):
                e.append(f"{c}: must be an array of objects"); continue
            if raw != json.dumps(v, ensure_ascii=False, separators=(",", ":")):
                e.append(f"{c}: not compact single-line JSON")
            if "\n" in raw or "\r" in raw:
                e.append(f"{c}: contains a line break")
            J[c] = v
    try:
        un = float(row["unallocated_budget_usd"])
        if not math.isfinite(un) or un < 0:
            e.append("unallocated_budget_usd negative or non-finite")
    except (ValueError, KeyError):
        e.append("unallocated_budget_usd not numeric"); un = None
    if not (row.get("rationale") or "").strip():
        e.append("rationale empty")
    for a in J.get("allocations_json", []):
        if not (isinstance(a.get("ad_variant_id"), str) and isinstance(a.get("scope"), dict) and isinstance(a["scope"].get("scope_id"), str) and is_num(a.get("allocation_usd")) and a["allocation_usd"] > 0):
            e.append(f"allocation malformed: {a}")
    if req and un is not None and "allocations_json" in J:
        tot = sum(a["allocation_usd"] for a in J["allocations_json"] if is_num(a.get("allocation_usd")))
        b = float(req["budget_usd"])
        if tot > b + 1e-6:
            e.append(f"allocations {tot} exceed budget {b}")
        if abs(b - tot - un) > 0.01:
            e.append(f"unallocated {un} != budget {b} - allocations {tot}")
    for m in J.get("decision_metrics_json", []):
        if not (isinstance(m.get("ad_variant_id"), str) and isinstance(m.get("scope"), dict)):
            e.append("decision metric missing ad_variant_id/scope"); continue
        for k in ("primary", "secondary"):
            o = m.get(k)
            if not isinstance(o, dict) or not all(f in o for f in ("name", "value", "unit", "status")):
                e.append(f"{k} metric missing name/value/unit/status"); continue
            if o["status"] not in STATUS:
                e.append(f"{k} status {o['status']!r} not allowed")
            if o["value"] is not None and not is_num(o["value"]):
                e.append(f"{k} value not numeric/null")
            if o["status"] in ("pending", "unavailable") and o["value"] is not None:
                e.append(f"{k} has a value although status is {o['status']}")
        s = m.get("secondary") or {}
        if isinstance(s, dict) and s:
            if s.get("operator") not in OPS or not is_num(s.get("limit")):
                e.append("secondary missing operator/limit")
            if s.get("meets_limit") not in (True, False, None):
                e.append("meets_limit must be true/false/null")
            if s.get("status") != "confirmed" and s.get("meets_limit") is True:
                e.append("meets_limit true although secondary is not confirmed")
    for c in J.get("creative_recommendations_json", []):
        if not ("element" in c and "proposed_change" in c and "ad_variant_id" in c):
            e.append(f"creative recommendation missing element/proposed_change/ad_variant_id: {list(c)}")
    for c in J.get("comparisons_json", []):
        if c.get("status") not in ("analyzed", "proposed"):
            e.append(f"comparison status {c.get('status')!r}"); continue
        for k in ("arms", "varied", "held_fixed"):
            if not isinstance(c.get(k), list) or not all(isinstance(x, str) for x in c[k]):
                e.append(f"comparison {k} must be a list of strings")
        if c["status"] == "analyzed" and not (c.get("comparison_id") and c.get("finding")):
            e.append("analyzed comparison needs comparison_id and finding")
        if c["status"] == "proposed" and (c.get("comparison_id") is not None or not c.get("decision_rule")):
            e.append("proposed comparison needs null comparison_id and decision_rule")
        for k in ("fits_budget", "fits_deadline"):
            if k in c and c[k] not in (True, False):
                e.append(f"{k} must be boolean")
    for r in J.get("evidence_refs_json", []):
        if not (isinstance(r.get("source_id"), str) and r["source_id"] and isinstance(r.get("detail"), str) and r["detail"]):
            e.append(f"evidence ref missing source_id/detail: {r}")
    return e


def validate_file(output, requests):
    errs = []
    raw = open(output, "rb").read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return ["file is not valid UTF-8"]
    if "\r" in text:
        errs.append("file contains CR characters (LF line endings required)")
    if text.startswith("﻿"):
        errs.append("file starts with a BOM")
    rows = list(csv.reader(text.splitlines(), lineterminator="\n")) if False else list(csv.reader(open(output, encoding="utf-8", newline="")))
    if not rows or rows[0] != HEADER:
        return errs + [f"header mismatch: {rows[0] if rows else None}"]
    req = list(csv.DictReader(open(requests, encoding="utf-8", newline="")))
    data = [dict(zip(HEADER, r)) for r in rows[1:]]
    if any(len(r) != len(HEADER) for r in rows[1:]):
        errs.append("a record has the wrong number of fields")
    ids, rids = [d["case_id"] for d in data], [r["case_id"] for r in req]
    if len(data) != len(req):
        errs.append(f"{len(data)} records but {len(req)} scored requests")
    if len(set(ids)) != len(ids):
        errs.append("duplicate case_id")
    if ids != rids:
        miss, extra = set(rids) - set(ids), set(ids) - set(rids)
        errs.append(f"case_id order/coverage differs from input (missing {sorted(miss)[:5]}, extra {sorted(extra)[:5]}, order_ok={not miss and not extra and sorted(ids) == sorted(rids) and ids == rids})")
    byid = {r["case_id"]: r for r in req}
    for d in data:
        for x in validate_row(d, byid.get(d["case_id"])):
            errs.append(f"{d['case_id']}: {x}")
    return errs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=os.path.join(ROOT, "output.csv"))
    ap.add_argument("--requests", default=os.path.join(ROOT, "dataset", "marketing_requests.csv"))
    a = ap.parse_args()
    errs = validate_file(a.output, a.requests)
    print(f"{len(errs)} validation errors in {a.output}")
    for x in errs[:40]:
        print("  ", x)
    sys.exit(1 if errs else 0)
