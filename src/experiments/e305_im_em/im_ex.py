#!/usr/bin/env python3
"""e305 IM-EX 解剖(dev,e306 最终提交):只错一轮(原库执行 EX)的对话里,错轮在首轮 / 追问,池中有无 EX 正确候选,正确簇与胜出簇的票差。"""
import os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e291_im_concentration')]
import conc as C


def ex(a):
    from t2sql.genutil import ex_correct
    import sqlite3
    s, g, db = a
    p = f'{REPO}/data/sparc/database/{db}/{db}.sqlite'
    def run(q):
        con = sqlite3.connect(f'file:{p}?mode=ro', uri=True); con.text_factory = lambda b: b.decode(errors='ignore')
        try: r = con.execute(q).fetchall(); return sorted(map(repr, r))
        finally: con.close()
    try:
        import sys as _s; _s.path.insert(0, f'{REPO}/eval')
        from eval.exec_eval import eval_exec_match
        return a, bool(eval_exec_match(db=p, p_str=s, g_str=g, plug_value=False, keep_distinct=False, progress_bar_for_each_datapoint=False))
    except Exception:
        return a, False


def main():
    import sel as S
    T = S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl')
    sub = [l.rstrip('\n') for l in open(os.path.join(REPO, 'src/experiments/e305_im_em/pred_e306_em.sql'), encoding='utf-8')]
    it = iter(sub); fin = []
    for i in range(max(C.by) + 1):
        if i > 0: next(it)
        for j in sorted(C.by.get(i, {})): fin.append(next(it))
    from h1_rule import rewrite as h1b
    fin = [h1b(s, r['question'], True) or s for s, r in zip(fin, C.R)]
    jobs = sorted({(s, r['gold'], r['db_id']) for s, r in zip(fin, C.R)} | {(c['sql'], C.R[q]['gold'], C.R[q]['db_id']) for q, t in enumerate(T) for c in t['cands'] if c['sql']})
    with ProcessPoolExecutor(8) as exe: EX = dict(exe.map(ex, jobs, chunksize=16))
    ok = [EX[(s, r['gold'], r['db_id'])] for s, r in zip(fin, C.R)]
    D = defaultdict(list)
    for q, r in enumerate(C.R): D[r['dialog_id']].append(q)
    print(f'QM-EX {100*sum(ok)/len(ok):.2f} IM-EX {100*sum(all(ok[q] for q in qs) for qs in D.values())/len(D):.2f}')
    c = Counter()
    for qs in D.values():
        bad = [q for q in qs if not ok[q]]
        if len(bad) != 1: continue
        q = bad[0]; t = T[q]; pos = '首轮' if q == qs[0] else '追问'
        info = {}; S.select(t, info=info); g = info.get('groups', {}); w = info.get('win')
        cands = [dict(x) for x in t['cands']]
        if t.get('route') and t['route']['sql']: cands[0] = dict(t['route'], slot=0)
        right = [k for k, mem in g.items() if any(EX.get((cands[j]['sql'], C.R[q]['gold'], C.R[q]['db_id'])) for j in mem)]
        if not right: c[(pos, '池无 EX 正确')] += 1; continue
        best = max(len(g[k]) for k in right); d = len(g[w]) - best if w is not None else 99
        c[(pos, '池有:' + ('同簇(代表挑错)' if w in right else ('票差 ≤1' if d <= 1 else ('票差 2–3' if d <= 3 else '票差 ≥4'))))] += 1
    print('只错一轮(EX)的对话:', sum(c.values()))
    for k, v in sorted(c.items()): print(f'   {k[0]} · {k[1]}:{v}')


if __name__ == '__main__':
    main()
