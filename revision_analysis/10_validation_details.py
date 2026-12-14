"""Validation details used in the discussion: single-seed ensembles, run lengths, border anchoring at low = 0.1,
and the error analysis by fall code and position."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from common import *
import decoders as D
from abc2027 import evaluate as ev

folds, seeds, views, kbf, hours, st, events, event_map, part_map = load_all()
FN = [f for f, _ in folds]
avg = {m: average_tracks(st[m]) for m in MODELS}
oof = mix_n(avg, (0.5, 0.0, 0.5))
val_ids, member, _ = load_val(event_map, part_map)
dur = {sid: round(max(p["t_end"] for p in part_map[sid]) * 50) / 50 for sid in val_ids}
pv = val_views(val_ids, event_map, dur)
fold_preds = [{sid: (member[("resnet", f)][sid][0], 0.5 * member[("resnet", f)][sid][1] + 0.5 * member[("long", f)][sid][1]) for sid in val_ids} for f in FN]
full = average_tracks(fold_preds)
out = {}
for seed in (2027, 2028):   # fold-averaged ensemble of one seed, submitted decoder at high = 0.70
    fp = []
    for f in FN:
        r = load_tracks(MP / f"val_resnet_{f}_{seed}.npz"); l = load_tracks(MP / f"val_long_{f}_{seed}.npz")
        fp.append({sid: (r[sid][0], 0.5 * r[sid][1] + 0.5 * l[sid][1]) for sid in val_ids})
    rr = report(average_tracks(fp), pv, "peak", dict(FIXED, high=0.7, low=0.1))
    out[f"val_single_seed_{seed}"] = rr["ranking_score"]["f1_mean"]
def run_median(tr):
    L = []
    for s, (t, p) in tr.items():
        _, runs = D.runs_of(t, p, 0.65, 0.1); L += [(b - a) / 10 for a, b in runs]
    return float(np.median(L))
out["run_median_oof_by_fold"] = {f: run_median({k: oof[k] for k in kbf[f]}) for f in FN}
out["run_median_val_fold_models"] = [run_median(x) for x in fold_preds]
out["run_median_val_ensemble"] = run_median(full)
out["val_border_anchored_high066_low010"] = report(full, pv, "v5", dict(FIXED, high=0.66, low=0.1))["ranking_score"]["f1_mean"]
pr = predict(full, pv, "peak", dict(FIXED, high=0.66, low=0.1))
rep = base.event_report(evaluate, pr, pv, val_ids)
out["val_by_theta"] = {k: (v["f1"], v["tp"], v["fp"], v["fn"]) for k, v in rep["by_theta"].items()}
out["val_mean_tiou_03"] = rep["by_theta"]["0.3"]["mean_tiou"]; out["val_ignored_predictions"] = rep["by_theta"]["0.3"]["n_ignored_predictions"]
rows = []
for sid in val_ids:
    g = base.event_ground(pv, [sid]); P = [x for x in pr if x["stream_id"] == sid]
    res = ev._match_stream(g, P, 0.3); hit = {gi for _, gi, _ in res["pairs"]}
    scored = [e for e in pv[sid]["events"] if not (base.truth(e["ignore"]) or str(e["quality"]).lower() == "low" or base.truth(e["needs_review"]))]
    for gi, e in enumerate(res["scored"]):
        src = [x for x in scored if abs(x["t_start"] - e["t_start"]) < 1e-9 and abs(x["t_end"] - e["t_end"]) < 1e-9][0]
        rows.append(dict(code=src["fall_type"], position=src["dataset"], hit=gi in hit))
df = pd.DataFrame(rows)
out["val_detected_by_code"] = {k: [int(v.hit.sum()), int(len(v))] for k, v in df.groupby("code")}
out["val_chute04_by_position"] = {k: [int(v.hit.sum()), int(len(v))] for k, v in df[df.code == "Chute04"].groupby("position")}
print(json.dumps(out, indent=1, default=float))
json.dump(out, open(RESULTS / "validation_details.json", "w"), indent=1, default=float)
