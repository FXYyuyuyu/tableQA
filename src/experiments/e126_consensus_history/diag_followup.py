"""e126 诊断:池在追问轮上错在哪里(dev,独立历史池,选择器 A;gold 只用于诊断)。"""
import sys, re, numpy as np
from collections import Counter, defaultdict
sys.path.insert(0, 'src/experiments/e126_consensus_history'); sys.path.insert(0, 'src/experiments/e124_turn_relation')
import analyze as A
import sqlglot
from sqlglot import exp
R, N = A.R, A.N


def parse(s):
    try: return sqlglot.parse_one(s, read='sqlite')
    except Exception: return None


def feats(a):
    if a is None: return None
    sel = tuple(sorted(e.sql().lower() for e in (a.args.get('expressions') or [])))
    tabs = tuple(sorted({t.name.lower() for t in a.find_all(exp.Table)}))
    w = a.args.get('where')
    conj = frozenset(x.sql().lower() for x in (w.this.flatten() if w and isinstance(w.this, exp.And) else ([w.this] if w else [])))
    grp = tuple(sorted(e.sql().lower() for e in (a.args.get('group').expressions if a.args.get('group') else [])))
    return dict(sel=sel, tabs=tabs, conj=conj, grp=grp, order=bool(a.args.get('order')), lim=bool(a.args.get('limit')),
                agg=any(list(e.find_all(exp.AggFunc)) for e in (a.args.get('expressions') or [])))


def rel(p, c):
    fp, fc = feats(parse(p)), feats(parse(c))
    if not fp or not fc: return 'unparsed'
    if fp['tabs'] != fc['tabs']: return 'switch'
    same_sel = fp['sel'] == fc['sel']; same_grp = fp['grp'] == fc['grp']
    sp, sc = fp['conj'], fc['conj']
    if same_sel and same_grp:
        if sc > sp: return 'refine'
        if sc < sp: return 'relax'
        if sc != sp: return 'replace'
        if (fp['order'], fp['lim']) != (fc['order'], fc['lim']): return 'sort'
        return 'same'
    if sp == sc and not same_sel: return 'proj'
    if fc['agg'] != fp['agg'] or not same_grp: return 'aggregate'
    return 'mixed'


def main(SQL, TS, pick, name):
    P = TS[np.arange(N), pick]
    byd = defaultdict(list)
    for q in range(N): byd[A.DLG[q]].append(q)
    prev = {}; hist_ok = {}
    for v in byd.values():
        v.sort(key=lambda q: R[q]['turn_id'])
        for i in range(1, len(v)):
            prev[v[i]] = v[i-1]; hist_ok[v[i]] = all(P[x] for x in v[:i])
    U = sorted(prev)
    print(f'\n##### {name}:追问轮 {len(U)},池正确 {100*np.mean([P[q] for q in U]):.2f}')
    for hk in (True, False):
        idx = [q for q in U if hist_ok[q] == hk]
        wrong = [q for q in idx if not P[q]]
        orc = [q for q in wrong if TS[q].max()]
        print(f'  池历史{"全对" if hk else "有错"}:{len(idx)} 轮,池错 {len(wrong)}({100*len(wrong)/len(idx):.1f}%),其中池内有正解 {len(orc)}')
        if not hk: continue
        # 承接关系:胜出者 vs 上一轮提交;gold_t vs gold_{t-1}
        conf = Counter(); cnt = Counter(); avail = Counter()
        for q in idx:
            pq = prev[q]; cp = SQL[pq][pick[pq]]
            gr = rel(R[pq]['gold'], R[q]['gold']); wr = rel(cp, SQL[q][pick[q]])
            cnt[(gr == wr, bool(P[q]))] += 1
            if not P[q]:
                conf[(gr, wr)] += 1
                rels = {rel(cp, SQL[q][r]) for r in range(8) if TS[q][r]}
                avail[('关系同类' if gr == wr else '关系错判', 'gold类正解在池' if gr in rels else ('其他正解在池' if rels else '池内无正解'))] += 1
        n_same = cnt[(True, True)] + cnt[(True, False)]; n_diff = cnt[(False, True)] + cnt[(False, False)]
        print(f'    胜出者承接关系与 gold 同类 {n_same}({100*n_same/len(idx):.1f}%),同类时池正确 {100*cnt[(True,True)]/max(1,n_same):.1f}%;'
              f'不同类 {n_diff},正确 {100*cnt[(False,True)]/max(1,n_diff):.1f}%')
        print('    池错轮 × 正解可得性:', dict(avail))
        print('    池错轮最常见 (gold 关系 → 胜出关系):', conf.most_common(10))


if __name__ == '__main__':
    bS, bT, bp = A.baseline()
    main(bS, bT, bp, '当前环境独立池')
    import trajvote as T
    cS, cT = T.pool_from_cache()
    base, _ = T.run([list(x) for x in cS], cT, 1.0)
    # 复原 cache 池的等权选择
    from poolsel import select
    cp = np.array([select(cS[q], R[q]['db_id'])[0] for q in range(N)])
    main(cS, cT, cp, 'F 时代原 8 候选')
