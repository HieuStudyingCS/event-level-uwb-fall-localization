"""Shared helpers for the revision analyses (reads only the saved ensemble_v9 outputs; no training).

Environment variables:
  ABC_ROOT          official package abc2027_uwb_train_v1 (streams_events.csv, streams_composition.csv, src/abc2027/evaluate.py)
  ABC_OUTPUTS       the outputs/ folder of this archive (default: ../outputs)
  ABC_MEMBER_PROBS  validation probabilities of every member (default: outputs/ensemble_v9/member_probs)
  ABC_RESULTS       where the JSON results are written (default: ./results)
"""
import os, sys, json, types, numpy as np, pandas as pd
from pathlib import Path
from collections import defaultdict
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import base_lite as base
DATA = Path(os.environ.get("ABC_ROOT", "/content/abc2027_uwb_train_v1"))
PKG = Path(os.environ.get("ABC_OUTPUTS", HERE.parent / "outputs"))
RESULTS = Path(os.environ.get("ABC_RESULTS", HERE / "results"))
RESULTS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(DATA / "src"))
try:
    import h5py  # noqa: F401  (the official scorer imports it; only needed to read raw streams)
except ImportError:
    sys.modules["h5py"] = types.ModuleType("h5py")
from abc2027.evaluate import evaluate
RUNS = {"resnet": PKG/"resnet_lstm_v4_cv6", "cnn": PKG/"cnn_tcn_v6_cv6", "long": PKG/"cnn_tcn_v9_cv6"}
MODELS = list(RUNS)
STEP = 0.25
WEIGHT_GRID = [tuple(round(x, 4) for x in w) for w in
               ((a*STEP, b*STEP, 1 - (a+b)*STEP) for a in range(int(1/STEP)+1) for b in range(int(1/STEP)+1-a))]
HIGHS = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
LOWS = [0.1, 0.2, 0.3, 0.4]
FIXED = dict(min_s=0.5, max_s=8.0, merge_gap=0.5)
THETAS = (0.1, 0.3, 0.5)
RATE_HIGHS = [round(x, 2) for x in np.arange(0.30, 0.961, 0.01)]
W_NEIGH = [[j for j, v in enumerate(WEIGHT_GRID) if max(abs(a-b) for a, b in zip(u, v)) <= STEP + 1e-9] for u in WEIGHT_GRID]

def load_tracks(path):
    with np.load(path) as saved:
        return {str(key): (saved[f"t{i}"], saved[f"p{i}"]) for i, key in enumerate(saved["keys"])}

def slice_view_len(n_times, a, b):
    k0, k1 = -(-a // 5), min(b // 5, n_times)
    return k0, k1

def build_fold_views(part_map, event_map, n_raw_map, holdout):
    views = {}
    for sid, n_raw in n_raw_map.items():
        parts = part_map.get(sid, [])
        for side, spans in base.exclusive_ranges(parts, n_raw, holdout).items():
            for number, (a, b) in enumerate(spans):
                if b - a < 50: continue
                k0, k1 = slice_view_len(n_raw//5, a, b)
                if k1 - k0 < 10: continue
                present = {p["group"] for p in parts if base.overlap(a/50, b/50, p["t_start"], p["t_end"]) > 1e-6}
                vid = f"{sid}__{side}_{number:04d}"
                events = base.local_events(event_map.get(sid, []), a/50, b/50)
                views[vid] = {"side": side, "duration": (b-a)/50, "events": events, "groups": sorted(present),
                              "source_stream": sid, "a": a, "b": b, "nfr": k1-k0}
    return views

def average_tracks(track_list):
    keys = list(track_list[0])
    return {k: (track_list[0][k][0], np.mean([t[k][1] for t in track_list], axis=0)) for k in keys}

def mix_n(tracks_by_model, weights):
    used = [(tracks_by_model[m], w) for m, w in zip(MODELS, weights) if w > 0]
    keys = list(used[0][0])
    if len(used) == 1: return used[0][0]
    return {k: (used[0][0][k][0], sum(w*t[k][1] for t, w in used)) for k in keys}

def load_all():
    plan = json.loads((RUNS["resnet"]/"plan_cv.json").read_text()) if (RUNS["resnet"]/"plan_cv.json").exists() else None
    if plan is None:
        plan = json.loads(sorted(RUNS["resnet"].glob("plan_*.json"))[0].read_text())
    folds = [(f["name"], set(f["groups"])) for f in plan["folds"]]
    seeds = plan["seeds"]
    events, parts, event_map, part_map = base.read_metadata(DATA)
    train_ids = sorted(s for s in part_map if s.startswith("train_"))
    n_raw_map = {sid: int(round(max(p["t_end"] for p in part_map[sid])*50)) for sid in train_ids}
    views, keys_by_fold = {}, {}
    seed_tracks = {m: [dict() for _ in seeds] for m in MODELS}
    for fold, holdout in folds:
        fv = build_fold_views(part_map, event_map, n_raw_map, holdout)
        for m, run in RUNS.items():
            for i, seed in enumerate(seeds):
                tracks = load_tracks(run/fold/f"seed_{seed}"/"oof_tracks.npz")
                missing = set(tracks) - set(fv)
                if missing: raise ValueError(f"{m} {fold}: unknown views {sorted(missing)[:3]}")
                for vid, tr in tracks.items():
                    if len(tr[0]) != fv[vid]["nfr"]:
                        raise ValueError(f"length mismatch {fold} {vid} {len(tr[0])} vs {fv[vid]['nfr']}")
                    seed_tracks[m][i][f"{fold}|{vid}"] = tr
                    views[f"{fold}|{vid}"] = dict(fv[vid], fold=fold)
        keys_by_fold[fold] = sorted(k for k in views if k.startswith(fold+"|"))
    hours = {f: sum(views[k]["duration"] for k in ks)/3600 for f, ks in keys_by_fold.items()}
    return folds, seeds, views, keys_by_fold, hours, seed_tracks, events, event_map, part_map

def f1_of(c):
    return float(np.mean([2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0 for tp, fp, fn in c]))

def counts(rep):
    bt = {round(float(t), 2): v for t, v in rep["by_theta"].items()}
    return np.array([[bt[t]["tp"], bt[t]["fp"], bt[t]["fn"]] for t in THETAS], dtype=float)

def decode_peak(times, probs, duration, high=0.6, low=0.2, min_s=0.5, max_s=8.0, merge_gap=0.5):
    action, pstart, pend = base.smooth(probs[0], 5), base.smooth(probs[1], 3), base.smooth(probs[2], 3)
    n, proposals = len(times), []
    for a, b in base.boolean_runs(action >= low):
        if action[a:b].max() < high:
            continue
        peak = a + int(np.argmax(action[a:b]))
        left, right = max(0, a-10), min(n, b+10)
        s = left + int(np.argmax(pstart[left:peak+1]))
        e = peak + int(np.argmax(pend[peak:right]))
        start, end = float(times[s]), float(times[e]+0.05)
        if not min_s <= end-start <= max_s:
            start, end = float(times[a]-0.05), float(times[b-1]+0.05)
        start, end = max(0, start), min(duration, end)
        if not min_s-1e-6 <= end-start <= max_s+1e-6:
            continue
        proposals.append({"t_start": start, "t_end": end, "score": float(np.percentile(action[a:b], 90)), "t_alarm": None})
    return merge(proposals, merge_gap, max_s)

def merge(proposals, merge_gap, max_s):
    merged = []
    for event in sorted(proposals, key=lambda p: p["t_start"]):
        if merged and event["t_start"]-merged[-1]["t_end"] <= merge_gap and max(event["t_end"], merged[-1]["t_end"])-merged[-1]["t_start"] <= max_s:
            merged[-1]["t_end"] = max(event["t_end"], merged[-1]["t_end"])
            merged[-1]["score"] = max(event["score"], merged[-1]["score"])
        else:
            merged.append(dict(event))
    return merged

DECODE = {"v5": base.decode, "peak": decode_peak}

def predict(tracks, views, dtype, decoder):
    return [dict(e, stream_id=k) for k, (t, p) in tracks.items() for e in DECODE[dtype](t, p, views[k]["duration"], **decoder)]

def report(tracks, views, dtype, decoder):
    return base.event_report(evaluate, predict(tracks, views, dtype, decoder), views, list(tracks))

def fold_counts(preds, views, keys_by_fold):
    by_view = defaultdict(list)
    for p in preds: by_view[p["stream_id"]].append(p)
    return {f: counts(base.event_report(evaluate, [p for k in ks for p in by_view[k]], views, ks)) for f, ks in keys_by_fold.items()}

MP = Path(os.environ.get("ABC_MEMBER_PROBS", PKG / "ensemble_v9" / "member_probs"))
FOLD_NAMES = ['f1_a4', 'f2_a5', 'f3_a6', 'f5_a9', 'f6_a10', 'f7_a12']

def load_val(event_map, part_map):
    val_ids = sorted(s for s in part_map if s.startswith("val_"))
    member = {}
    for m in ("resnet", "long"):
        for f in FOLD_NAMES:
            member[(m, f)] = average_tracks([load_tracks(MP/f"val_{m}_{f}_{s}.npz") for s in (2027, 2028)])
    n_frames = {sid: len(member[("resnet", FOLD_NAMES[0])][sid][0]) for sid in val_ids}
    return val_ids, member, n_frames

def val_views(val_ids, event_map, dur):
    return {sid: {"side": "public", "duration": dur[sid], "events": base.local_events(event_map.get(sid, []), 0, dur[sid])} for sid in val_ids}
