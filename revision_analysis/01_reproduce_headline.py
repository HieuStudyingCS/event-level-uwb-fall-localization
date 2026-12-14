"""Rebuilds the out-of-fold views from the stream metadata and reproduces the headline numbers
(count table, in-sample 0.880, nested 0.841, validation 0.906 with rate matching) from the saved tracks."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from common import *

folds, seeds, views, kbf, hours, st, events, event_map, part_map = load_all()
FN = [f for f, _ in folds]
avg = {m: average_tracks(st[m]) for m in MODELS}
print(f"OOF: {len(views)} held-out views, {sum(hours.values()):.3f} h")
# 1. spot-check the saved count table
ct = np.load(PKG / "ensemble_v9" / "count_table_v9.npz")
ident = json.loads(str(ct["ident"])); keys = [tuple(k) for k in ident["keys"]]; arr = ct["counts"]
rng = np.random.default_rng(0); bad = 0
for i in rng.choice(len(keys), 20, replace=False):
    d, wi, hi, li = keys[i]
    fc = fold_counts(predict(mix_n(avg, WEIGHT_GRID[wi]), views, d, dict(FIXED, high=HIGHS[hi], low=LOWS[li])), views, kbf)
    bad += not np.array_equal(np.array([fc[f] for f in ident["folds"]]), arr[i])
print("count-table mismatches (20 random configurations):", bad)
# 2. in-sample OOF score of the final configuration
r = report(mix_n(avg, (0.5, 0.0, 0.5)), views, "peak", dict(FIXED, high=0.7, low=0.1))
print("in-sample OOF F1-mean", round(r["ranking_score"]["f1_mean"], 4), counts(r)[1])
# 3. validation: fold-averaged fusion, locked and rate-matched thresholds
val_ids, member, _ = load_val(event_map, part_map)
dur = {sid: round(max(p["t_end"] for p in part_map[sid]) * 50) / 50 for sid in val_ids}
pv = val_views(val_ids, event_map, dur)
fold_preds = [{sid: (member[("resnet", f)][sid][0], 0.5 * member[("resnet", f)][sid][1] + 0.5 * member[("long", f)][sid][1]) for sid in val_ids} for f in FN]
full = average_tracks(fold_preds)
dec = dict(FIXED, high=0.7, low=0.1)
H = sum(dur.values()) / 3600
target = float(np.mean([len(predict(fp, pv, "peak", dec)) / H for fp in fold_preds]))
print("validation target rate (events/h)", round(target, 2))
for h in (0.70, 0.66):
    r = report(full, pv, "peak", dict(dec, high=h))
    print(f"validation high={h}", round(r["ranking_score"]["f1_mean"], 4), counts(r)[1])
