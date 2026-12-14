"""Alternative decoders on identical fused probabilities (revision analysis)."""
import numpy as np
from common import base, merge

def runs_of(times, probs, high, low):
    """Hysteresis runs on the smoothed action channel (same as the submitted decoders)."""
    action = base.smooth(probs[0], 5)
    out = []
    for a, b in base.boolean_runs(action >= low):
        if action[a:b].max() < high:
            continue
        out.append((a, b))
    return action, out

def finish(proposals, duration, min_s, max_s, merge_gap):
    return merge(proposals, merge_gap, max_s)

def decode_runs(times, probs, duration, high=0.6, low=0.2, min_s=0.5, max_s=8.0, merge_gap=0.5):
    """Standard thresholding: events are the hysteresis runs of the action probability."""
    action, runs = runs_of(times, probs, high, low)
    props = []
    for a, b in runs:
        start, end = float(times[a]-0.05), float(times[b-1]+0.05)
        start, end = max(0, start), min(duration, end)
        if not min_s-1e-6 <= end-start <= max_s+1e-6:
            continue
        props.append({"t_start": start, "t_end": end, "score": float(np.percentile(action[a:b], 90)), "t_alarm": None})
    return merge(props, merge_gap, max_s)

def decode_single(times, probs, duration, thr=0.5, min_s=0.5, max_s=8.0, merge_gap=0.5):
    return decode_runs(times, probs, duration, high=thr, low=thr, min_s=min_s, max_s=max_s, merge_gap=merge_gap)

# ---------------- boundary regression ----------------
def run_features(times, action, a, b, kind):
    n = len(action)
    length = (b - a) / 10.0
    if kind == "stats":
        seg = action[a:b]
        c = a + int(np.argmax(seg))
        return np.array([length, (c - a) / 10.0, (b - 1 - c) / 10.0, seg.max(), seg.mean(), np.mean(seg >= 0.5)])
    if kind == "profile":
        idx_s = np.clip(np.arange(a-10, a+11), 0, n-1)
        idx_e = np.clip(np.arange(b-11, b+10), 0, n-1)
        return np.r_[length, action[idx_s], action[idx_e]]
    raise ValueError(kind)

def collect_runs(tracks, views, high, low, kind):
    """All runs with features, run borders and regression targets (scored GT with max tIoU>0)."""
    rows = []
    for key, (times, probs) in tracks.items():
        action, runs = runs_of(times, probs, high, low)
        gts = [e for e in views[key]["events"] if not (base.truth(e["ignore"]) or str(e["quality"]).lower() == "low" or base.truth(e["needs_review"]))]
        for a, b in runs:
            rs, re = float(times[a]-0.05), float(times[b-1]+0.05)
            best, target = 0.0, None
            for g in gts:
                inter = max(0.0, min(re, g["t_end"]) - max(rs, g["t_start"]))
                union = max(re, g["t_end"]) - min(rs, g["t_start"])
                iou = inter / union if union > 0 else 0.0
                if iou > best:
                    best, target = iou, (g["t_start"] - rs, g["t_end"] - re)
            rows.append(dict(key=key, a=a, b=b, rs=rs, re=re, x=run_features(times, action, a, b, kind),
                             score=float(np.percentile(action[a:b], 90)), target=target))
    return rows

class Ridge:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
    def fit(self, X, Y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - self.mu) / self.sd
        self.ym = Y.mean(0)
        A = Z.T @ Z + self.alpha * np.eye(Z.shape[1])
        self.W = np.linalg.solve(A, Z.T @ (Y - self.ym))
        return self
    def predict(self, X):
        return ((X - self.mu) / self.sd) @ self.W + self.ym

def fit_regressor(rows, alpha=1.0):
    tr = [r for r in rows if r["target"] is not None]
    X = np.array([r["x"] for r in tr]); Y = np.array([r["target"] for r in tr])
    return Ridge(alpha).fit(X, Y)

def apply_regressor(rows, reg, views, min_s=0.5, max_s=8.0, merge_gap=0.5):
    by_key = {}
    if rows:
        off = reg.predict(np.array([r["x"] for r in rows]))
    for r, (ds, de) in zip(rows, off if rows else []):
        dur = views[r["key"]]["duration"]
        start, end = r["rs"] + ds, r["re"] + de
        if not min_s <= end - start <= max_s:
            start, end = r["rs"], r["re"]
        start, end = max(0, start), min(dur, end)
        if not min_s-1e-6 <= end-start <= max_s+1e-6:
            continue
        by_key.setdefault(r["key"], []).append({"t_start": start, "t_end": end, "score": r["score"], "t_alarm": None})
    return [dict(e, stream_id=k) for k, props in by_key.items() for e in merge(props, merge_gap, max_s)]
