import sys, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from common import *
import units as U
import pandas as pd
folds, seeds, views, kbf, hours, st, events, event_map, part_map = load_all()
FN = [f for f, _ in folds]
avg = {m: average_tracks(st[m]) for m in MODELS}

def segs_for_oof(key):
    v = views[key]; sid = v["source_stream"]; a, b = v["a"]/50, v["b"]/50
    out = []
    for p in part_map[sid]:
        ov = base.overlap(a, b, p["t_start"], p["t_end"])
        if ov > 1e-6:
            out.append((max(p["t_start"], a)-a, min(p["t_end"], b)-a, f"{sid}:{p['segment_id']}"))
    return out
segs_oof = {k: segs_for_oof(k) for k in views}

# nested picks of the submitted procedure (plateau-all)
picks = pd.read_csv(str(PKG/'ensemble_v9')+'/nested_cv_picks_v9.csv')
picks = picks[picks.rule == "plateau_all"].set_index("held_out")
res = {"folds": {}}
strata_nested, strata_ins = [], []
for f in FN:
    r = picks.loc[f]
    w = (r.w_resnet, r.w_cnn, r.w_long)
    keys = kbf[f]
    tr = {k: v for k, v in mix_n(avg, w).items() if k in set(keys)}
    pr = predict(tr, views, r.decoder_type, dict(FIXED, high=float(r.high), low=float(r.low)))
    byk = defaultdict(list)
    for p in pr: byk[p["stream_id"]].append(p)
    uc, hits = U.unit_counts(byk, {k: views[k] for k in keys}, {k: segs_oof[k] for k in keys})
    tot = sum(uc.values())
    # in-sample (locked config)
    tr2 = {k: v for k, v in mix_n(avg, (0.5, 0.0, 0.5)).items() if k in set(keys)}
    pr2 = predict(tr2, views, "peak", dict(FIXED, high=0.7, low=0.1))
    byk2 = defaultdict(list)
    for p in pr2: byk2[p["stream_id"]].append(p)
    uc2, _ = U.unit_counts(byk2, {k: views[k] for k in keys}, {k: segs_oof[k] for k in keys})
    tot2 = sum(uc2.values())
    bs = U.boot([uc], 10000, seed=1)
    strata_nested.append(uc); strata_ins.append(uc2)
    res["folds"][f] = dict(nested_f1=U.f1m(tot), tp=int(tot[1,0]), fp=int(tot[1,1]), fn=int(tot[1,2]),
                           f1_05=U.f1m(tot[2:3]), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                           ins_f1=U.f1m(tot2), ins_tp=int(tot2[1,0]), ins_fp=int(tot2[1,1]), ins_fn=int(tot2[1,2]),
                           n_units=len(uc), hours=hours[f], scored=int(tot[1,0]+tot[1,2]),
                           pick=f"{r.decoder_type} w={w} high={r.high} low={r.low}")
    print(f, res["folds"][f], flush=True)
bs_all = U.boot(strata_nested, 10000, seed=2)
tot_all = sum(sum(u.values()) for u in strata_nested)
res["nested_pooled"] = dict(f1=U.f1m(tot_all), ci=[float(np.percentile(bs_all, 2.5)), float(np.percentile(bs_all, 97.5))])
bs_ins = U.boot(strata_ins, 10000, seed=3)
res["ins_pooled"] = dict(f1=U.f1m(sum(sum(u.values()) for u in strata_ins)), ci=[float(np.percentile(bs_ins, 2.5)), float(np.percentile(bs_ins, 97.5))])
fold_f1 = [res["folds"][f]["nested_f1"] for f in FN]
res["fold_sd"] = float(np.std(fold_f1, ddof=1)); res["fold_mean"] = float(np.mean(fold_f1))
print("pooled", res["nested_pooled"], res["ins_pooled"], "mean/sd", res["fold_mean"], res["fold_sd"])

# ---- validation per subject ----
val_ids, member, _ = load_val(event_map, part_map)
dur = {sid: round(max(p["t_end"] for p in part_map[sid])*50)/50 for sid in val_ids}
pv = val_views(val_ids, event_map, dur)
fold_preds = [{sid: (member[("resnet", f)][sid][0], 0.5*member[("resnet", f)][sid][1] + 0.5*member[("long", f)][sid][1]) for sid in val_ids} for f in FN]
full = average_tracks(fold_preds)
sub = pd.read_csv(str(PKG/'ensemble_v9')+'/ensemble_v9_val_submission.csv')
mine = predict(full, pv, "peak", dict(FIXED, high=0.66, low=0.1))
print("submission rows", len(sub), "recomputed", len(mine))
byk = defaultdict(list)
for p in mine: byk[p["stream_id"]].append(p)
gmap = {}
segs_val = {}
for sid in val_ids:
    segs_val[sid] = []
    for p in part_map[sid]:
        grp = base.source_group(p["path"], p["kind"])
        subj = grp.split(":")[1] if p["kind"] in ("fall", "other") else "adl"
        segs_val[sid].append((p["t_start"], p["t_end"], f"{sid}:{p['segment_id']}"))
        gmap[f"{sid}:{p['segment_id']}"] = subj
uc, hits = U.unit_counts(byk, pv, segs_val)
tot = sum(uc.values())
bs = U.boot([uc], 10000, seed=4)
res["val"] = dict(f1=U.f1m(tot), tp=int(tot[1,0]), fp=int(tot[1,1]), fn=int(tot[1,2]), n_units=len(uc),
                  ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
print("val", res["val"])
for s in ("8", "9", "adl"):
    us = {u: c for u, c in uc.items() if gmap[u] == s}
    t = sum(us.values())
    b = U.boot([us], 10000, seed=5)
    res[f"val_{s}"] = dict(f1=U.f1m(t), tp=int(t[1,0]), fp=int(t[1,1]), fn=int(t[1,2]), f1_05=U.f1m(t[2:3]),
                           recall=[float(t[i,0]/(t[i,0]+t[i,2])) if t[i,0]+t[i,2] else None for i in range(3)],
                           fp_by_theta=[int(t[i,1]) for i in range(3)], n_units=len(us),
                           ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if s != "adl" else None)
    print("val subject", s, res[f"val_{s}"])
json.dump(res, open(str(RESULTS/'persubject.json'), 'w'), indent=1, default=float)
