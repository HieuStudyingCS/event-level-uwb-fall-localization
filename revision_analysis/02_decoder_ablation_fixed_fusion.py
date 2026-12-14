import sys, json, time, itertools
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from common import *
import decoders as D

W = (0.5, 0.0, 0.5)
folds, seeds, views, kbf, hours, st, events, event_map, part_map = load_all()
FN = [f for f, _ in folds]
avg = {m: average_tracks(st[m]) for m in MODELS}
oof = mix_n(avg, W)
val_ids, member, _ = load_val(event_map, part_map)
dur = {sid: round(max(p["t_end"] for p in part_map[sid])*50)/50 for sid in val_ids}
pv = val_views(val_ids, event_map, dur)
fold_preds = [{sid: (member[("resnet", f)][sid][0], 0.5*member[("resnet", f)][sid][1] + 0.5*member[("long", f)][sid][1]) for sid in val_ids} for f in FN]
full = average_tracks(fold_preds)
val_hours = sum(dur.values())/3600

HYS = [(hi, li) for hi in range(len(HIGHS)) for li in range(len(LOWS)) if LOWS[li] < HIGHS[hi]]
SINGLE = [round(x, 2) for x in np.arange(0.10, 0.901, 0.05)]

def hys_dec(key): return dict(FIXED, high=HIGHS[key[0]], low=LOWS[key[1]])

def neighbours(key, keys, kind):
    if kind == "single":
        i = SINGLE.index(key)
        return [SINGLE[j] for j in (i-1, i, i+1) if 0 <= j < len(SINGLE)]
    hi, li = key
    return [(a, b) for a in (hi-1, hi, hi+1) for b in (li-1, li, li+1) if (a, b) in keys]

def select_key(table, use_folds, kind):
    keys = list(table)
    score = {k: f1_of(sum(table[k][f] for f in use_folds)) for k in keys}
    fa = {k: sum(table[k][f][1, 1] for f in use_folds) for k in keys}
    kset = set(keys)
    val = {k: float(np.mean([score[n] for n in neighbours(k, kset, kind)])) for k in keys}
    return max(keys, key=lambda k: (round(val[k], 10), round(score[k], 10), -fa[k], -keys.index(k)))

def nested_plain(table, kind):
    total, picks = np.zeros((3, 3)), {}
    for k in FN:
        key = select_key(table, [f for f in FN if f != k], kind)
        total += table[key][k]; picks[k] = key
    return total, picks

def summarize(c):
    return dict(f1_01=f1_of(c[0:1]), f1_03=f1_of(c[1:2]), f1_05=f1_of(c[2:3]), f1_mean=f1_of(c), tp=int(c[1, 0]), fp=int(c[1, 1]), fn=int(c[1, 2]))

def val_report(preds):
    r = base.event_report(evaluate, preds, pv, val_ids)
    c = counts(r)
    p = r["by_theta"]["0.3"]
    return dict(summarize(c), start_med=p["start_error_median_abs"], end_med=p["end_error_median_abs"], n_pred=len(preds))

def rate(preds): return len(preds)/val_hours

results = {}
t0 = time.time()
# ---- decoders with fixed rules ----
specs = {
  "single": ("single", SINGLE, lambda tr, vw, k: [dict(e, stream_id=s) for s, (t, p) in tr.items() for e in D.decode_single(t, p, vw[s]["duration"], thr=k, **FIXED)]),
  "runs": ("hys", HYS, lambda tr, vw, k: [dict(e, stream_id=s) for s, (t, p) in tr.items() for e in D.decode_runs(t, p, vw[s]["duration"], **hys_dec(k))]),
  "border": ("hys", HYS, lambda tr, vw, k: predict(tr, vw, "v5", hys_dec(k))),
  "peak": ("hys", HYS, lambda tr, vw, k: predict(tr, vw, "peak", hys_dec(k))),
}
for name, (kind, grid, fn) in specs.items():
    table = {k: fold_counts(fn(oof, views, k), views, kbf) for k in grid}
    total, picks = nested_plain(table, kind)
    locked = select_key(table, FN, kind)
    ins = sum(table[locked][f] for f in FN)
    vr = val_report(fn(full, pv, locked))
    # label-free rate matching on validation
    target = float(np.mean([rate(fn(fp, pv, locked)) for fp in fold_preds]))
    if kind == "single":
        cands = [round(x, 2) for x in np.arange(0.05, 0.961, 0.01)]
        mk = lambda h: h
    else:
        cands = [h for h in RATE_HIGHS if h > LOWS[locked[1]]]
        mk = lambda h: ("H", h)
    def dec_at(h):
        if kind == "single": return fn(full, pv, h)
        tr = full
        d = dict(FIXED, high=h, low=LOWS[locked[1]])
        if name == "runs": return [dict(e, stream_id=s) for s, (t, p) in tr.items() for e in D.decode_runs(t, p, pv[s]["duration"], **d)]
        return predict(tr, pv, "v5" if name == "border" else "peak", d)
    rates = {h: rate(dec_at(h)) for h in cands}
    ref = locked if kind == "single" else HIGHS[locked[0]]
    hm = min(cands, key=lambda h: (abs(rates[h]-target), abs(h-ref)))
    vrm = val_report(dec_at(hm))
    results[name] = dict(nested=summarize(total), picks={k: str(v) for k, v in picks.items()},
                         per_fold_nested={k: summarize(table[picks[k]][k]) for k in FN},
                         locked=str(locked if kind == "single" else (HIGHS[locked[0]], LOWS[locked[1]])), in_sample=summarize(ins),
                         val_locked=vr, val_target_rate=target, val_matched_high=hm, val_rate_matched=vrm)
    print(name, "nested", round(f1_of(total), 4), summarize(total), "| locked", results[name]["locked"], round(f1_of(ins), 4),
          "| val", round(vr["f1_mean"], 4), "| rm", hm, round(vrm["f1_mean"], 4), f"{time.time()-t0:.0f}s", flush=True)

# ---- thresholding + boundary regression (cross-fitted, nested) ----
for feat in ("stats", "profile"):
    rows_by_key = {k: D.collect_runs(oof, views, HIGHS[k[0]], LOWS[k[1]], feat) for k in HYS}
    fold_of = lambda key: key.split("|")[0]
    def decode_fold(k, fit_folds, target_folds):
        rows = rows_by_key[k]
        reg = D.fit_regressor([r for r in rows if fold_of(r["key"]) in fit_folds])
        preds = D.apply_regressor([r for r in rows if fold_of(r["key"]) in target_folds], reg, views)
        return fold_counts(preds, views, {f: kbf[f] for f in target_folds})
    total, picks, per_fold = np.zeros((3, 3)), {}, {}
    for k in FN:
        inner = [f for f in FN if f != k]
        table = {key: {} for key in HYS}
        for key in HYS:
            for j in inner:
                table[key].update(decode_fold(key, [f for f in inner if f != j], [j]))
        key = select_key(table, inner, "hys")
        c = decode_fold(key, inner, [k])[k]
        total += c; picks[k] = key; per_fold[k] = summarize(c)
    # locked: cross-fitted 6-fold table, then regressor on all six folds for validation
    table6 = {key: {} for key in HYS}
    for key in HYS:
        for j in FN:
            table6[key].update(decode_fold(key, [f for f in FN if f != j], [j]))
    locked = select_key(table6, FN, "hys")
    ins = sum(table6[locked][f] for f in FN)
    reg = D.fit_regressor(rows_by_key[locked])
    def dec_val(tr, h):
        rows = D.collect_runs(tr, pv, h, LOWS[locked[1]], feat)
        return D.apply_regressor(rows, reg, pv)
    vr = val_report(dec_val(full, HIGHS[locked[0]]))
    target = float(np.mean([rate(dec_val(fp, HIGHS[locked[0]])) for fp in fold_preds]))
    cands = [h for h in RATE_HIGHS if h > LOWS[locked[1]]]
    rates = {h: rate(dec_val(full, h)) for h in cands}
    hm = min(cands, key=lambda h: (abs(rates[h]-target), abs(h-HIGHS[locked[0]])))
    vrm = val_report(dec_val(full, hm))
    name = f"regress_{feat}"
    results[name] = dict(nested=summarize(total), picks={k: str(v) for k, v in picks.items()}, per_fold_nested=per_fold,
                         locked=str((HIGHS[locked[0]], LOWS[locked[1]])), in_sample=summarize(ins), val_locked=vr,
                         val_target_rate=target, val_matched_high=hm, val_rate_matched=vrm,
                         n_train_runs=sum(r["target"] is not None for r in rows_by_key[locked]))
    print(name, "nested", round(f1_of(total), 4), summarize(total), "| locked", results[name]["locked"], round(f1_of(ins), 4),
          "| val", round(vr["f1_mean"], 4), "| rm", hm, round(vrm["f1_mean"], 4), f"{time.time()-t0:.0f}s", flush=True)

json.dump(results, open(str(RESULTS/'decoder_ablation.json'), 'w'), indent=1, default=float)
