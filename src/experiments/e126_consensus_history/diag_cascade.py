"""e126 诊断二:级联轮的错误分量是否从上一轮"原样继承"。
错误分量(执行结果层面,主库):
  proj  行数相同且两侧结果的值集合有交(同一批行、看的列不同)——输出目标错
  rows  其余(行范围不同 / 空 vs 非空)——行范围错
继承 = 上一轮提交错且错误分量与本轮相同。"""
import sys, numpy as np
from collections import Counter, defaultdict
sys.path.insert(0, 'src/experiments/e126_consensus_history')
import analyze as A
from poolsel import exq
from mtsql.execution import executor
from poolsel import dbp
R, N = A.R, A.N


def comp(sql, gold, db):
    e = executor.run(sql or '', dbp(db)); g = executor.run(gold, dbp(db))
    if e.status != 'ok': return 'err'
    if g.status != 'ok': return '?'
    if e.n_rows == g.n_rows and e.n_rows > 0:
        ve = {v for r in e.rows for v in r}; vg = {v for r in g.rows for v in r}
        if ve & vg or len(e.columns) != len(g.columns): return 'proj'
    if e.n_rows == g.n_rows == 0: return 'proj'
    return 'rows'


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
    first_err = Counter(comp(SQL[q][pick[q]], R[q]['gold'], R[q]['db_id']) for q in range(N) if A.FIRST[q] and not P[q])
    print(f'\n##### {name}\n  首轮错误分量:{dict(first_err)}')
    for hk in (True, False):
        wrong = [q for q in U if hist_ok[q] == hk and not P[q]]
        c = Counter(comp(SQL[q][pick[q]], R[q]['gold'], R[q]['db_id']) for q in wrong)
        print(f'  追问·池历史{"全对" if hk else "有错"} 池错 {len(wrong)}:{dict(c)}')
    # 紧邻上一轮错 → 本轮
    tab = Counter()
    for q in U:
        pq = prev[q]
        if P[pq]: continue
        pc = comp(SQL[pq][pick[pq]], R[pq]['gold'], R[pq]['db_id'])
        cc = 'ok' if P[q] else comp(SQL[q][pick[q]], R[q]['gold'], R[q]['db_id'])
        tab[(pc, cc)] += 1
    print('  上一轮错(分量) → 本轮:', sorted(tab.items(), key=lambda kv: -kv[1]))
    for pc in ('proj', 'rows'):
        n = sum(v for (a, b), v in tab.items() if a == pc)
        if n: print(f'    上一轮 {pc} 错 {n}:本轮对 {100*tab[(pc,"ok")]/n:.1f}%,本轮同分量错 {100*tab[(pc,pc)]/n:.1f}%')


if __name__ == '__main__':
    bS, bT, bp = A.baseline()
    main(bS, bT, bp, '当前环境独立池(A)')
