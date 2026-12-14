"""Torch-free helpers copied verbatim from BASE_SOURCE of code/abc2027_v9_colab.ipynb."""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import lfilter


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=float, allow_nan=False), encoding="utf-8")

def truth(value):
    return str(value).strip().lower() in {"1", "true", "yes"}

def overlap(a, b, c, d):
    return max(0.0, min(b, d)-max(a, c))

def source_group(path, kind):
    pattern = r"_(\d+)\.json$" if kind == "adl" else r"Test_P\d+_(\d+)"
    match = re.search(pattern, str(path))
    if match is None:
        raise ValueError(f"Cannot parse source group: {path}")
    return f"{kind}:{match.group(1)}"

def boolean_runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]

def exclusive_ranges(parts, n_frames, holdout):
    fit, val = np.zeros(n_frames, bool), np.zeros(n_frames, bool)
    for part in parts:
        a = max(0, int(round(float(part["t_start"])*50)))
        b = min(n_frames, int(round(float(part["t_end"])*50)))
        (val if part["group"] in holdout else fit)[a:b] = True
    return {"fit": boolean_runs(fit & ~val), "holdout": boolean_runs(val & ~fit)}

def local_events(events, start, end):
    rows = []
    for event in events:
        a, b = float(event["t_start"]), float(event["t_end"])
        if overlap(start, end, a, b) <= 0:
            continue
        row = dict(event)
        row["truncated"] = a < start or b > end
        row["ignore"] = truth(event["ignore"]) or row["truncated"]
        row["t_start"], row["t_end"] = max(a, start)-start, min(b, end)-start
        rows.append(row)
    return rows

def read_metadata(root):
    events = pd.read_csv(root/"streams_events.csv")
    parts = pd.read_csv(root/"streams_composition.csv")
    parts["group"] = [source_group(p, k) for p, k in zip(parts.path, parts.kind)]
    return (events, parts,
            {sid: g.to_dict("records") for sid, g in events.groupby("stream_id")},
            {sid: g.to_dict("records") for sid, g in parts.groupby("stream_id")})

def smooth(x, width):
    return np.convolve(np.pad(x, (width//2, width//2), mode="edge"), np.ones(width)/width, mode="valid")

def decode(times, probs, duration, high=0.6, low=0.2, min_s=0.5, max_s=8.0, merge_gap=0.5):
    action, pstart, pend = smooth(probs[0], 5), smooth(probs[1], 3), smooth(probs[2], 3)
    proposals = []
    for a, b in boolean_runs(action >= low):
        if action[a:b].max() < high:
            continue
        left, right = max(0, a-10), min(len(times), b+10)
        s = left+int(np.argmax(pstart[left:min(len(times), a+11)]))
        base = max(0, b-11)
        e = base+int(np.argmax(pend[base:right]))
        start, end = float(times[s]), float(times[e]+0.05)
        if not min_s <= end-start <= max_s:
            start, end = float(times[a]-0.05), float(times[b-1]+0.05)
        start, end = max(0, start), min(duration, end)
        if not min_s-1e-6 <= end-start <= max_s+1e-6:
            continue
        proposals.append({"t_start": start, "t_end": end, "score": float(np.percentile(action[a:b], 90)), "t_alarm": None})
    merged = []
    for event in sorted(proposals, key=lambda p: p["t_start"]):
        if merged and event["t_start"]-merged[-1]["t_end"] <= merge_gap and max(event["t_end"], merged[-1]["t_end"])-merged[-1]["t_start"] <= max_s:
            merged[-1]["t_end"] = max(event["t_end"], merged[-1]["t_end"])
            merged[-1]["score"] = max(event["score"], merged[-1]["score"])
        else:
            merged.append(event)
    return merged

def predict_tracks(tracks, views, decoder):
    return [dict(event, stream_id=key) for key, (times, probs) in tracks.items()
            for event in decode(times, probs, views[key]["duration"], **decoder)]

def event_ground(views, keys, ignore_flagged=True):
    ground = []
    for key in keys:
        for e in views[key]["events"]:
            flagged = str(e["quality"]).lower() == "low" or truth(e["needs_review"])
            ground.append({"stream_id": key, "t_start": e["t_start"], "t_end": e["t_end"],
                           "ignore": truth(e["ignore"]) or (ignore_flagged and flagged)})
    return ground

def event_report(evaluate, predictions, views, keys, ignore_flagged=True):
    return evaluate(event_ground(views, keys, ignore_flagged), predictions,
                    {key: views[key]["duration"] for key in keys})
