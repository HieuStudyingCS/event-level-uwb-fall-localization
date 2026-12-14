import sys, json, ast
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from common import *
folds, seeds, views, kbf, hours, st, events, event_map, part_map = load_all()
FN = [f for f, _ in folds]
F = json.load(open(str(RESULTS/'fusion.json')))
val_ids, member, _ = load_val(event_map, part_map)
dur = {sid: round(max(p["t_end"] for p in part_map[sid])*50)/50 for sid in val_ids}
pv = val_views(val_ids, event_map, dur)
def rep(tr, d, dec):
    r = report(tr, pv, d, dec); c = counts(r)
    return round(r["ranking_score"]["f1_mean"], 4), int(c[1, 0]), int(c[1, 1]), int(c[1, 2]), round(f1_of(c[2:3]), 3)
def ens(m): return average_tracks([member[(m, f)] for f in FN])
for name, m in (("RL", "resnet"), ("CT16", "long")):
    lk = ast.literal_eval(F["out"][f"{name}|v5+peak|plateau_all"]["locked"])
    d, wi, hi, li = lk
    dec = dict(FIXED, high=HIGHS[hi], low=LOWS[li])
    tr = ens(m)
    print(name, "own", lk, dec, rep(tr, d, dec), "| fusion decoder", rep(tr, "peak", dict(FIXED, high=0.7, low=0.1)))
