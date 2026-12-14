"""Decoder ablation with the full search: fusion weights AND thresholds selected inside the nested loop (plateau-all)."""
import sys, json, time
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from common import *
import decoders as D
folds, seeds, views, kbf, hours, st, events, event_map, part_map = load_all()
FN = [f for f, _ in folds]
avg = {m: average_tracks(st[m]) for m in MODELS}
tracks_by_wi = {wi: mix_n(avg, w) for wi, w in enumerate(WEIGHT_GRID)}
HYS = [(hi, li) for hi in range(len(HIGHS)) for li in range(len(LOWS)) if LOWS[li] < HIGHS[hi]]
SINGLE = [round(x, 2) for x in np.arange(0.10, 0.901, 0.05)]

def nb(key, keys):
    wi, k = key
    if isinstance(k, float):
        i = SINGLE.index(k); ks = [SINGLE[j] for j in (i-1, i, i+1) if 0 <= j < len(SINGLE)]
    else:
        ks = [(a, b) for a in (k[0]-1, k[0], k[0]+1) for b in (k[1]-1, k[1], k[1]+1)]
    return [(w, x) for w in W_NEIGH[wi] for x in ks if (w, x) in keys]

def select_key(table, use, rule="plateau_all"):
    keys = list(table); kset = set(keys)
    score = {k: f1_of(sum(table[k][f] for f in use)) for k in keys}
    fa = {k: sum(table[k][f][1, 1] for f in use) for k in keys}
    val = score if rule == "argmax" else {k: float(np.mean([score[n] for n in nb(k, kset)])) for k in keys}
    return max(keys, key=lambda k: (round(val[k], 10), round(score[k], 10), -fa[k], -keys.index(k)))

def summarize(c):
    return dict(f1_01=f1_of(c[0:1]), f1_03=f1_of(c[1:2]), f1_05=f1_of(c[2:3]), f1_mean=f1_of(c), tp=int(c[1, 0]), fp=int(c[1, 1]), fn=int(c[1, 2]))

res = {}
t0 = time.time()
ct = np.load(str(PKG/'ensemble_v9')+'/count_table_v9.npz')
ident = json.loads(str(ct["ident"])); keys = [tuple(k) for k in ident["keys"]]; arr = ct["counts"]
for dtype in ("v5", "peak"):
    table = {(k[1], (k[2], k[3])): {f: arr[i, j] for j, f in enumerate(FN)} for i, k in enumerate(keys) if k[0] == dtype}
    total = np.zeros((3, 3)); picks = {}
    for k in FN:
        key = select_key(table, [f for f in FN if f != k]); total += table[key][k]; picks[k] = key
    res[dtype] = dict(nested=summarize(total), picks={k: str(v) for k, v in picks.items()})
    print(dtype, res[dtype]["nested"], f"{time.time()-t0:.0f}s", flush=True)

for name, grid, fn in (("single", SINGLE, lambda tr, k: [dict(e, stream_id=s) for s, (t, p) in tr.items() for e in D.decode_single(t, p, views[s]["duration"], thr=k, **FIXED)]),
                       ("runs", HYS, lambda tr, k: [dict(e, stream_id=s) for s, (t, p) in tr.items() for e in D.decode_runs(t, p, views[s]["duration"], **dict(FIXED, high=HIGHS[k[0]], low=LOWS[k[1]]))])):
    table = {(wi, k): fold_counts(fn(tracks_by_wi[wi], k), views, kbf) for wi in range(len(WEIGHT_GRID)) for k in grid}
    total = np.zeros((3, 3)); picks = {}
    for k in FN:
        key = select_key(table, [f for f in FN if f != k]); total += table[key][k]; picks[k] = key
    res[name] = dict(nested=summarize(total), picks={k: str(v) for k, v in picks.items()})
    print(name, res[name]["nested"], f"{time.time()-t0:.0f}s", flush=True)

fold_of = lambda key: key.split("|")[0]
for feat in ("stats", "profile"):
    rows = {(wi, k): D.collect_runs(tracks_by_wi[wi], views, HIGHS[k[0]], LOWS[k[1]], feat) for wi in range(len(WEIGHT_GRID)) for k in HYS}
    print("collected", feat, f"{time.time()-t0:.0f}s", flush=True)
    def dfold(key, fit, tgt):
        r = rows[key]
        reg = D.fit_regressor([x for x in r if fold_of(x["key"]) in fit])
        preds = D.apply_regressor([x for x in r if fold_of(x["key"]) in tgt], reg, views)
        return fold_counts(preds, views, {f: kbf[f] for f in tgt})
    total = np.zeros((3, 3)); picks = {}
    for k in FN:
        inner = [f for f in FN if f != k]
        table = {key: {} for key in rows}
        for key in rows:
            for j in inner:
                table[key].update(dfold(key, [f for f in inner if f != j], [j]))
        key = select_key(table, inner)
        total += dfold(key, inner, [k])[k]; picks[k] = key
        print("  ", feat, k, key, f"{time.time()-t0:.0f}s", flush=True)
    res[f"regress_{feat}"] = dict(nested=summarize(total), picks={k: str(v) for k, v in picks.items()})
    print(feat, res[f"regress_{feat}"]["nested"], f"{time.time()-t0:.0f}s", flush=True)
    json.dump(res, open(str(RESULTS/'decoder_ablation_full.json'), 'w'), indent=1, default=float)
json.dump(res, open(str(RESULTS/'decoder_ablation_full.json'), 'w'), indent=1, default=float)
