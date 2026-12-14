import sys, json, ast
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from common import *
import decoders as D, units as U
folds, seeds, views, kbf, hours, st, events, event_map, part_map = load_all()
FN = [f for f, _ in folds]
avg = {m: average_tracks(st[m]) for m in MODELS}
oof = mix_n(avg, (0.5, 0.0, 0.5))
R = json.load(open(str(RESULTS/'decoder_ablation.json')))
def segs_for_oof(key):
    v = views[key]; sid = v["source_stream"]; a, b = v["a"]/50, v["b"]/50
    return [(max(p["t_start"], a)-a, min(p["t_end"], b)-a, f"{sid}:{p['segment_id']}") for p in part_map[sid] if base.overlap(a, b, p["t_start"], p["t_end"]) > 1e-6]
segs_oof = {k: segs_for_oof(k) for k in views}
val_ids, member, _ = load_val(event_map, part_map)
dur = {sid: round(max(p["t_end"] for p in part_map[sid])*50)/50 for sid in val_ids}
pv = val_views(val_ids, event_map, dur)
fold_preds = [{sid: (member[("resnet", f)][sid][0], 0.5*member[("resnet", f)][sid][1] + 0.5*member[("long", f)][sid][1]) for sid in val_ids} for f in FN]
full = average_tracks(fold_preds)
segs_val = {sid: [(p["t_start"], p["t_end"], f"{sid}:{p['segment_id']}") for p in part_map[sid]] for sid in val_ids}

def hd(h, l): return dict(FIXED, high=h, low=l)
def by_key(preds):
    d = defaultdict(list)
    for p in preds: d[p["stream_id"]].append(p)
    return d
def dec(name, tr, vw, key):
    if name == "single": return [dict(e, stream_id=s) for s, (t, p) in tr.items() for e in D.decode_single(t, p, vw[s]["duration"], thr=key, **FIXED)]
    h, l = key
    if name == "runs": return [dict(e, stream_id=s) for s, (t, p) in tr.items() for e in D.decode_runs(t, p, vw[s]["duration"], **hd(h, l))]
    if name == "border": return predict(tr, vw, "v5", hd(h, l))
    if name == "peak": return predict(tr, vw, "peak", hd(h, l))
    raise ValueError(name)
def key_of(name, s):
    v = ast.literal_eval(s)
    if name == "single": return float(v)
    return (HIGHS[v[0]], LOWS[v[1]]) if isinstance(v[0], int) else v

units_oof, units_val = {}, {}
fold_of = lambda key: key.split("|")[0]
for name in ("single", "runs", "border", "peak", "regress_stats", "regress_profile"):
    preds = []
    for f in FN:
        key = key_of(name, R[name]["picks"][f])
        tr = {k: oof[k] for k in kbf[f]}
        if name.startswith("regress"):
            feat = name.split("_")[1]
            rows = D.collect_runs(oof, views, key[0], key[1], feat)
            reg = D.fit_regressor([r for r in rows if fold_of(r["key"]) != f])
            preds += D.apply_regressor([r for r in rows if fold_of(r["key"]) == f], reg, views)
        else:
            preds += dec(name, tr, views, key)
    uc, _ = U.unit_counts(by_key(preds), views, segs_oof)
    units_oof[name] = uc
    lk = key_of(name, R[name]["locked"])
    if name.startswith("regress"):
        feat = name.split("_")[1]
        rows = D.collect_runs(oof, views, lk[0], lk[1], feat)
        reg = D.fit_regressor(rows)
        vp = D.apply_regressor(D.collect_runs(full, pv, lk[0], lk[1], feat), reg, pv)
    else:
        vp = dec(name, full, pv, lk)
    uv, _ = U.unit_counts(by_key(vp), pv, segs_val)
    units_val[name] = uv
    print(name, round(U.f1m(sum(uc.values())), 4), R[name]["nested"]["f1_mean"], "| val", round(U.f1m(sum(uv.values())), 4), R[name]["val_locked"]["f1_mean"], flush=True)

def paired(units, a, b, strata, n=10000, seed=7):
    rng = np.random.default_rng(seed)
    ids = [sorted(s) for s in strata]
    A = [np.array([units[a][u] for u in s]) for s in ids]
    B = [np.array([units[b][u] for u in s]) for s in ids]
    d = np.empty(n)
    for i in range(n):
        ta, tb = np.zeros((3, 3)), np.zeros((3, 3))
        for xa, xb in zip(A, B):
            idx = rng.integers(0, len(xa), len(xa))
            ta += xa[idx].sum(0); tb += xb[idx].sum(0)
        d[i] = U.f1m(tb) - U.f1m(ta)
    point = U.f1m(sum(units[b].values())) - U.f1m(sum(units[a].values()))
    return dict(diff=point, ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], p_le0=float(np.mean(d <= 0)))

strata_oof = []
for f in FN:
    s = set()
    for k in kbf[f]: s |= {x[2] for x in segs_oof[k]}
    strata_oof.append(s)
strata_val = [set(u for sid in val_ids for _, _, u in segs_val[sid])]
out = {}
for a, b in [("single", "runs"), ("runs", "regress_stats"), ("runs", "regress_profile"), ("runs", "border"), ("border", "peak"), ("runs", "peak"), ("regress_profile", "peak"), ("single", "peak")]:
    out[f"{a}->{b}"] = dict(oof=paired(units_oof, a, b, strata_oof), val=paired(units_val, a, b, strata_val))
    print(a, "->", b, out[f"{a}->{b}"], flush=True)
json.dump(out, open(str(RESULTS/'paired.json'), 'w'), indent=1)
