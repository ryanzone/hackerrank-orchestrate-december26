"""Deterministic hard-constraint layer. Takes a model-proposed plan and returns a feasible one.
The model proposes WHAT to fund; Python decides what is ALLOWED and does all arithmetic."""
import math
import re
from collections import defaultdict


def min_outcomes(question):
    m = re.search(r"at least (\d+) confirmed (?:qualifying )?outcomes", question, re.I)
    return int(m.group(1)) if m else 0


def key(c):
    return f"{c['ad_id']}@{c['scope_id']}"


def check_plan(req, cands, proposed):
    """proposed: list of {ad_id, scope_id, usd}. Returns (feasible_allocs[(cand, usd)], remaining, notes)."""
    budget = float(req["budget_usd"])
    need = min_outcomes(req["question"])
    by = {(c["ad_id"], c["scope_id"]): c for c in cands}
    notes, merged = [], defaultdict(float)
    for p in proposed or []:
        try:
            ad, sid, usd = str(p["ad_id"]), str(p["scope_id"]), float(p["usd"])
        except (KeyError, TypeError, ValueError):
            notes.append(f"dropped malformed entry {p!r}")
            continue
        if usd <= 0:
            continue
        merged[(ad, sid)] += usd
    used, scope_used, feasible, remaining = {}, defaultdict(float), [], budget
    # keep model order (it expresses priority); amounts clamped in that order
    for (ad, sid), usd in merged.items():
        c = by.get((ad, sid))
        if c is None:
            notes.append(f"{ad}@{sid}: no such candidate, dropped")
            continue
        if c["scope"]["eligible"] != 1:
            notes.append(f"{ad}@{sid}: scope ineligible, dropped")
            continue
        if c["p_status"] != "confirmed" or c["cpo"] is None:
            notes.append(f"{ad}@{sid}: primary result not confirmed, dropped")
            continue
        if c["meets"] is not True:
            notes.append(f"{ad}@{sid}: secondary limit not confirmed as met, dropped")
            continue
        if need and c["outcomes"] < need:
            notes.append(f"{ad}@{sid}: {c['outcomes']} confirmed outcomes < required {need}, dropped")
            continue
        room = min(usd, remaining)
        cap = c["scope"]["max_spend_usd"]
        if cap is not None:
            room = min(room, cap - scope_used[sid])
        lim = c["ad_limit"]
        if lim is not None and lim["max_spend_usd"] is not None:
            room = min(room, lim["max_spend_usd"])
        room = float(math.floor(room + 1e-9))
        if room < usd - 1e-9:
            notes.append(f"{ad}@{sid}: clamped {usd:g} -> {room:g}")
        if room <= 0:
            continue
        feasible.append((c, room))
        scope_used[sid] += room
        remaining -= room
    return feasible, remaining, notes

