import sys, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from common import *
folds, seeds, views, kbf, hours, st, events, event_map, part_map = load_all()
FN = [f for f, _ in folds]
def select(table, folds_, rule="plateau_all"):
    score = {k: f1_of(sum(v[f] for f in folds_)) for k, v in table.items()}
    fa = {k: sum(v[f][1, 1] for f in folds_) for k, v in table.items()}
    def box(k):
        d, wi, hi, li = k
        return [score[n] for n in ((d, a, b, c) for a in W_NEIGH[wi] for b in (hi-1, hi, hi+1) for c in (li-1, li, li+1)) if n in score]
    value = {k: float(np.mean(box(k))) for k in score}
    order = list(table)
    return max(order, key=lambda k: (round(value[k], 10), round(score[k], 10), -fa[k], -order.index(k)))
res = {}
for i, seed in enumerate(seeds):
    single = {m: st[m][i] for m in MODELS}
    table = {}
    for wi, w in enumerate(WEIGHT_GRID):
        tr = mix_n(single, w)
        for d in ("v5", "peak"):
            for hi in range(len(HIGHS)):
                for li in range(len(LOWS)):
                    if LOWS[li] < HIGHS[hi]:
                        table[(d, wi, hi, li)] = fold_counts(predict(tr, views, d, dict(FIXED, high=HIGHS[hi], low=LOWS[li])), views, kbf)
    total = np.zeros((3, 3))
    for f in FN:
        total += table[select(table, [g for g in FN if g != f])][f]
    lk = select(table, FN)
    ins = sum(table[lk][f] for f in FN)
    res[seed] = dict(nested=f1_of(total), tp=total[1, 0], fp=total[1, 1], fn=total[1, 2], locked=str(lk), in_sample=f1_of(ins))
    print(seed, res[seed], flush=True)
json.dump(res, open(str(RESULTS/'seeds.json'), 'w'), indent=1, default=float)
