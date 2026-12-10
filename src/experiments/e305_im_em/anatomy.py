#!/usr/bin/env python3
"""e305 IM-EM 差距解剖(dev,e286 部署提交,叠加 H1b + EM6 后的最终文件):
EM 错的对话中,按"最终提交在所有轮都执行正确(TS)"与否分层;只差 EM 的轮:EM 正确写法在胜出簇 / 其他簇 / 池中没有;
EM 不匹配的子句分布(官方 partial match:select / where / group / order / and_or / IUEN / keywords 等)。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e149_oracle_anatomy'),
                os.path.join(REPO, 'src/experiments/e291_im_concentration')]
import conc as C


def emp(a):
    import anatomy as A
    from eval.evaluation import Evaluator
    s, g, db = a
    try:
        ev = Evaluator(); p, q = A.parsed(s, db), A.parsed(g, db)
        ok = bool(ev.eval_exact_match(p, q))
        bad = [k for k, v in ev.partial_scores.items() if v['f1'] != 1] if not ok else []
        return a, (ok, bad)
    except Exception: return a, (False, ['parse'])


def main():
    import sel as S
    T = S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl')
    sub = [l.rstrip('\n') for l in open(os.environ.get('PRED') or os.path.join(REPO, 'src/experiments/e286_em_select/pred_e286_em6.sql'), encoding='utf-8')]
    it = iter(sub); fin = []
    for i in range(max(C.by) + 1):
        if i > 0: next(it)
        for j in sorted(C.by.get(i, {})): fin.append(next(it))
    from h1_rule import rewrite as h1b
    fin = [h1b(s, r['question'], True) or s for s, r in zip(fin, C.R)]
    with ProcessPoolExecutor(8) as ex:
        TS = list(ex.map(C.ts, [(s, r['gold'], r['db_id']) for s, r in zip(fin, C.R)], chunksize=8))
        EMr = dict(ex.map(emp, [(s, r['gold'], r['db_id']) for s, r in zip(fin, C.R)], chunksize=8))
    D = defaultdict(list)
    for q, r in enumerate(C.R): D[r['dialog_id']].append(q)
    em = [EMr[(s, r['gold'], r['db_id'])][0] for s, r in zip(fin, C.R)]
    n_imem = sum(all(em[q] for q in qs) for qs in D.values())
    only_em = [qs for qs in D.values() if all(TS[q] for q in qs) and not all(em[q] for q in qs)]
    print(f'IM-EM 对 {n_imem} 段;所有轮 TS 对但有轮 EM 错 {len(only_em)} 段(其中只 1 轮 EM 错 {sum(1 for qs in only_em if sum(not em[q] for q in qs) == 1)} 段)')
    turns = [q for qs in only_em for q in qs if not em[q]]
    # 这些轮:池中 EM 正确的候选在哪
    jobs = sorted({(c['sql'], C.R[q]['gold'], C.R[q]['db_id']) for q in turns for c in T[q]['cands'] if c['sql']})
    with ProcessPoolExecutor(8) as ex: CE = dict(ex.map(emp, jobs, chunksize=8))
    where = Counter(); bad = Counter()
    for q in turns:
        t = T[q]; info = {}; S.select(t, info=info)
        g = info.get('groups', {}); w = info.get('win')
        cands = [dict(c) for c in t['cands']]
        if t.get('route') and t['route']['sql']: cands[0] = dict(t['route'], slot=0)
        okj = [j for j, c in enumerate(cands) if c['sql'] and CE.get((c['sql'], C.R[q]['gold'], C.R[q]['db_id']), (False,))[0]]
        if not okj: where['池中无 EM 正确写法'] += 1
        elif w is not None and any(j in g.get(w, []) for j in okj): where['胜出簇内有(选代表可修)'] += 1
        else: where['只在其他簇(执行结果不同)'] += 1
        for b in EMr[(fin[q], C.R[q]['gold'], C.R[q]['db_id'])][1]: bad[b] += 1
    print('只差 EM 的轮', len(turns), dict(where))
    print('不匹配子句', dict(bad.most_common(12)))


def dump():
    """列出只差 EM 的轮:我们的提交 / gold / 不匹配子句 / 胜出簇里 EM 正确的写法(若有)。"""
    import sel as S
    T = S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl')
    sub = [l.rstrip('\n') for l in open(os.environ.get('PRED') or os.path.join(REPO, 'src/experiments/e286_em_select/pred_e286_em6.sql'), encoding='utf-8')]
    it = iter(sub); fin = []
    for i in range(max(C.by) + 1):
        if i > 0: next(it)
        for j in sorted(C.by.get(i, {})): fin.append(next(it))
    from h1_rule import rewrite as h1b
    fin = [h1b(s, r['question'], True) or s for s, r in zip(fin, C.R)]
    with ProcessPoolExecutor(8) as ex:
        TS = list(ex.map(C.ts, [(s, r['gold'], r['db_id']) for s, r in zip(fin, C.R)], chunksize=8))
        EMr = dict(ex.map(emp, [(s, r['gold'], r['db_id']) for s, r in zip(fin, C.R)], chunksize=8))
    D = defaultdict(list)
    for q, r in enumerate(C.R): D[r['dialog_id']].append(q)
    em = [EMr[(s, r['gold'], r['db_id'])][0] for s, r in zip(fin, C.R)]
    for qs in D.values():
        if not all(TS[q] for q in qs) or all(em[q] for q in qs): continue
        for q in qs:
            if em[q]: continue
            info = {}; S.select(T[q], info=info); g = info.get('groups', {}); w = info.get('win')
            alt = [c['sql'] for j, c in enumerate(T[q]['cands']) if j in g.get(w, []) and emp((c['sql'], C.R[q]['gold'], C.R[q]['db_id']))[1][0]]
            print(f'[{",".join(EMr[(fin[q], C.R[q]["gold"], C.R[q]["db_id"])][1])}] {C.R[q]["question"]}\n   我们 {fin[q][:150]}\n   gold {C.R[q]["gold"][:150]}' +
                  (f'\n   簇内 EM 对 {alt[0][:150]}' if alt else ''))


if __name__ == '__main__':
    dump() if len(sys.argv) > 1 and sys.argv[1] == 'dump' else main()
