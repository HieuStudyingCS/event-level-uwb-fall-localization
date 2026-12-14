"""Per-segment TP/FP/FN attribution for cluster bootstrap (uses the official matching)."""
import numpy as np
from common import base, THETAS
from abc2027 import evaluate as ev

def ground_for(view):
    g = []
    for e in view["events"]:
        flagged = str(e["quality"]).lower() == "low" or base.truth(e["needs_review"])
        g.append({"t_start": e["t_start"], "t_end": e["t_end"], "ignore": base.truth(e["ignore"]) or flagged, "event_id": e.get("event_id")})
    return g

def assign(s, e, segs):
    best, bi = -1.0, None
    for i, (a, b, _) in enumerate(segs):
        ov = min(e, b) - max(s, a)
        if ov > best:
            best, bi = ov, i
    return segs[bi][2]

def unit_counts(preds_by_key, views, segs_by_key):
    """Return {unit_id: array (3 thetas x [tp, fp, fn])} and per-event TP flags at theta=0.3."""
    out = {}
    hits = {}
    for key, view in views.items():
        segs = segs_by_key[key]
        for u in {s[2] for s in segs}:
            out.setdefault(u, np.zeros((3, 3)))
        ground = ground_for(view)
        preds = preds_by_key.get(key, [])
        ignored = [g for g in ground if g["ignore"]]
        for ti, th in enumerate(THETAS):
            r = ev._match_stream(ground, preds, th)
            scored = r["scored"]
            matched_p = {p for p, _, _ in r["pairs"]}
            matched_g = {g for _, g, _ in r["pairs"]}
            for gi, g in enumerate(scored):
                u = assign(g["t_start"], g["t_end"], segs)
                if gi in matched_g:
                    out[u][ti, 0] += 1
                else:
                    out[u][ti, 2] += 1
                if th == 0.3:
                    hits[(key, g["event_id"])] = gi in matched_g
            for pi, p in enumerate(preds):
                if pi in matched_p:
                    continue
                if any(ev._intervals_overlap(p["t_start"], p["t_end"], g["t_start"]-ev.IGNORE_MARGIN_S, g["t_end"]+ev.IGNORE_MARGIN_S) for g in ignored):
                    continue
                out[assign(p["t_start"], p["t_end"], segs)][ti, 1] += 1
    return out, hits

def f1m(c):
    return float(np.mean([2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0 for tp, fp, fn in c]))

def boot(units_by_stratum, n=10000, seed=0):
    """Stratified cluster bootstrap: resample units with replacement within each stratum, pool counts."""
    rng = np.random.default_rng(seed)
    mats = [np.array(list(u.values())) for u in units_by_stratum]
    vals = np.empty(n)
    for i in range(n):
        tot = np.zeros((3, 3))
        for m in mats:
            idx = rng.integers(0, len(m), len(m))
            tot += m[idx].sum(0)
        vals[i] = f1m(tot)
    return vals
