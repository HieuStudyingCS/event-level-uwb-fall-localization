import sys, json, ast
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from common import *
import decoders as D, units as U
folds, seeds, views, kbf, hours, st, events, event_map, part_map = load_all()
FN = [f for f, _ in folds]
avg = {m: average_tracks(st[m]) for m in MODELS}
ct = np.load(str(PKG/'ensemble_v9')+'/count_table_v9.npz')
ident = json.loads(str(ct["ident"])); keys = [tuple(k) for k in ident["keys"]]; arr = ct["counts"]
table = {k: {f: arr[i, j] for j, f in enumerate(FN)} for i, k in enumerate(keys)}

def select(table, folds_, rule):
    score = {k: f1_of(sum(v[f] for f in folds_)) for k, v in table.items()}
    fa = {k: sum(v[f][1, 1] for f in folds_) for k, v in table.items()}
    def box(k, with_w):
        d, wi, hi, li = k
        ws = W_NEIGH[wi] if with_w else [wi]
        return [score[n] for n in ((d, a, b, c) for a in ws for b in (hi-1, hi, hi+1) for c in (li-1, li, li+1)) if n in score]
    value = score if rule == "argmax" else {k: float(np.mean(box(k, rule == "plateau_all"))) for k in score}
    order = list(table)
    return max(order, key=lambda k: (round(value[k], 10), round(score[k], 10), -fa[k], -order.index(k)))

def segs_for_oof(key):
    v = views[key]; sid = v["source_stream"]; a, b = v["a"]/50, v["b"]/50
    return [(max(p["t_start"], a)-a, min(p["t_end"], b)-a, f"{sid}:{p['segment_id']}") for p in part_map[sid] if base.overlap(a, b, p["t_start"], p["t_end"]) > 1e-6]
segs_oof = {k: segs_for_oof(k) for k in views}
def by_key(preds):
    d = defaultdict(list)
    for p in preds: d[p["stream_id"]].append(p)
    return d

systems = {"RL": lambda w: w == (1.0, 0.0, 0.0), "CT8": lambda w: w == (0.0, 1.0, 0.0), "CT16": lambda w: w == (0.0, 0.0, 1.0),
           "RL+CT8": lambda w: w[2] == 0, "RL+CT16": lambda w: w[1] == 0, "CT8+CT16": lambda w: w[0] == 0, "all": lambda w: True}
units, picks_all, out = {}, {}, {}
for name, allowed in systems.items():
    for dset in (("v5", "peak"), ("peak",), ("v5",)):
        sub = {k: v for k, v in table.items() if allowed(WEIGHT_GRID[k[1]]) and k[0] in dset}
        for rule in ("argmax", "plateau_thr", "plateau_all"):
            total, picks = np.zeros((3, 3)), {}
            for f in FN:
                key = select(sub, [g for g in FN if g != f], rule); total += sub[key][f]; picks[f] = key
            lk = select(sub, FN, rule)
            out[f"{name}|{'+'.join(dset)}|{rule}"] = dict(nested=f1_of(total), tp=total[1,0], fp=total[1,1], fn=total[1,2], locked=lk,
                                                          f1_05=f1_of(total[2:3]))
            if dset == ("v5", "peak") and rule == "plateau_all":
                preds = []
                for f in FN:
                    d, wi, hi, li = picks[f]
                    tr = {k: v for k, v in mix_n(avg, WEIGHT_GRID[wi]).items() if k in set(kbf[f])}
                    preds += predict(tr, views, d, dict(FIXED, high=HIGHS[hi], low=LOWS[li]))
                units[name], _ = U.unit_counts(by_key(preds), views, segs_oof)
                picks_all[name] = picks
for k, v in out.items():
    if k.endswith("plateau_all") or "|v5+peak|" in k:
        print(k, round(v["nested"], 4), int(v["tp"]), int(v["fp"]), int(v["fn"]), v["locked"])
strata = []
for f in FN:
    s = set()
    for k in kbf[f]: s |= {x[2] for x in segs_oof[k]}
    strata.append(sorted(s))
def paired(a, b, n=10000, seed=11):
    rng = np.random.default_rng(seed)
    A = [np.array([units[a][u] for u in s]) for s in strata]; B = [np.array([units[b][u] for u in s]) for s in strata]
    d = np.empty(n)
    for i in range(n):
        ta, tb = np.zeros((3, 3)), np.zeros((3, 3))
        for xa, xb in zip(A, B):
            idx = rng.integers(0, len(xa), len(xa)); ta += xa[idx].sum(0); tb += xb[idx].sum(0)
        d[i] = U.f1m(tb) - U.f1m(ta)
    return dict(diff=U.f1m(sum(units[b].values())) - U.f1m(sum(units[a].values())), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], p_le0=float(np.mean(d <= 0)))
pf = {}
for a in ("RL", "CT8", "CT16", "RL+CT8", "CT8+CT16"):
    pf[f"{a}->all"] = paired(a, "all"); print(a, "-> all", pf[f"{a}->all"])
# per-fold FP for CT16 vs all
for name in ("CT16", "all", "RL"):
    print(name, {f: tuple(int(x) for x in table[picks_all[name][f]][f][1]) for f in FN})
json.dump(dict(out={k: dict(v, locked=str(v["locked"])) for k, v in out.items()}, paired=pf, picks={n: {f: str(k) for f, k in p.items()} for n, p in picks_all.items()}),
          open(str(RESULTS/'fusion.json'), 'w'), indent=1, default=float)
