import sys, json, ast
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from common import *
import decoders as D
folds, seeds, views, kbf, hours, st, events, event_map, part_map = load_all()
FN = [f for f, _ in folds]
avg = {m: average_tracks(st[m]) for m in MODELS}
oof = mix_n(avg, (0.5, 0.0, 0.5))
R = json.load(open(str(RESULTS/'decoder_ablation.json')))
val_ids, member, _ = load_val(event_map, part_map)
dur = {sid: round(max(p["t_end"] for p in part_map[sid])*50)/50 for sid in val_ids}
pv = val_views(val_ids, event_map, dur)
fold_preds = [{sid: (member[("resnet", f)][sid][0], 0.5*member[("resnet", f)][sid][1] + 0.5*member[("long", f)][sid][1]) for sid in val_ids} for f in FN]
full = average_tracks(fold_preds)
def f1v(preds): return base.event_report(evaluate, preds, pv, val_ids)["ranking_score"]["f1_mean"]
def hd(h, l): return dict(FIXED, high=h, low=l)
# peak-sharpness statistic: mean max of action in runs, and mean run length, OOF vs val fold models vs val ensemble
def shape(tr, vw, h, l):
    L, P = [], []
    for s, (t, p) in tr.items():
        a_, runs = D.runs_of(t, p, h, l)
        for a, b in runs: L.append((b-a)/10); P.append(a_[a:b].max())
    return np.median(L), np.median(P), len(L)
print("shape OOF", shape(oof, views, 0.65, 0.1), "val fold0", shape(fold_preds[0], pv, 0.65, 0.1), "val ens", shape(full, pv, 0.65, 0.1))
for name in ("runs", "border", "peak", "regress_stats", "regress_profile"):
    lk = ast.literal_eval(R[name]["locked"]); h, l = lk
    if name.startswith("regress"):
        feat = name.split("_")[1]
        reg = D.fit_regressor(D.collect_runs(oof, views, h, l, feat))
        fn = lambda tr: D.apply_regressor(D.collect_runs(tr, pv, h, l, feat), reg, pv)
    elif name == "runs":
        fn = lambda tr: [dict(e, stream_id=s) for s, (t, p) in tr.items() for e in D.decode_runs(t, p, pv[s]["duration"], **hd(h, l))]
    else:
        fn = lambda tr, d=("v5" if name == "border" else "peak"): predict(tr, pv, d, hd(h, l))
    per = [f1v(fn(fp)) for fp in fold_preds]
    print(name, lk, "fold models mean", round(np.mean(per), 4), "min/max", round(min(per), 3), round(max(per), 3), "| ensemble", round(f1v(fn(full)), 4))
