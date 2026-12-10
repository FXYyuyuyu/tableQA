#!/usr/bin/env python3
"""e286 簇内"写法多数"选代表(ROBUST=1:只在与现役代表推理时副本签名相同的成员里选,副本只用本轮候选字面值,e280)(train 设计 / dev 参照):获胜簇成员按官方 EM 判定两两分组(EM 等价类),取成员最多的类(平票保留现役代表所在类),
类内仍用现役写法先验选代表。报:EM 与测试库口径 TS 的改对 / 改错(train TS = 自造测试库标签;dev = 官方)。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e149_oracle_anatomy')]


def emj(a):
    import anatomy as A
    from eval.evaluation import Evaluator
    s, g, db = a
    try: return a, bool(Evaluator().eval_exact_match(A.parsed(s, db), A.parsed(g, db)))
    except Exception: return a, False


def load(split):
    import sel as S
    T = S.prepare('train') if split == 'train' else S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl')
    if split == 'train':
        TS = json.load(open(os.path.join(REPO, 'src/experiments/e278_train_testsuite/ts_labels_train.json')))
        for t in T:
            for c in t['cands']: c['ok'] = bool(c['sql']) and bool(TS.get('\x1f'.join((c['sql'], t['gold'], t['db'])), 0))
    return S, T


def main():
    for sp in ('train', 'dev'):
        S, T = load(sp)
        plan = []
        for qi, t in enumerate(T):
            info = {}; ch = S.select(t, info=info)
            if 'win' not in info: plan.append((ch, None)); continue
            cands = [dict(c) for c in t['cands']]
            if t.get('route') and t['route']['sql']: cands[0] = dict(t['route'], slot=0)
            mem = [cands[j] for j in info['groups'][info['win']]]
            plan.append((ch, mem if len({m['sql'] for m in mem}) >= 2 else None))
        if os.environ.get('ROBUST'):
            sys.path.insert(0, os.path.join(REPO, 'src/experiments/e280_subcluster')); sys.path.insert(0, os.path.join(REPO, 'src/experiments/e278_train_testsuite'))
            import j5 as SUB
            jobs = []
            for qi, (ch, mem) in enumerate(plan):
                if mem: jobs.append((qi, T[qi]['db'], sorted({m['sql'] for m in mem}), [c['sql'] for c in T[qi]['cands'] if c['sql']]))
            with ProcessPoolExecutor(20) as ex: SIG = dict(ex.map(SUB.work, jobs, chunksize=2))
            plan = [(ch, [m for m in mem if SIG[qi].get(m['sql']) == SIG[qi].get(ch['sql'])] if mem else None) for qi, (ch, mem) in enumerate(plan)]
            plan = [(ch, mem if mem and len({m['sql'] for m in mem}) >= 2 else None) for ch, mem in plan]
        pairs = sorted({(a['sql'], b['sql'], T[qi]['db']) for qi, (ch, mem) in enumerate(plan) if mem for a in mem for b in mem if a['sql'] < b['sql']})
        gjobs = sorted({(m['sql'], T[qi]['gold'], T[qi]['db']) for qi, (ch, mem) in enumerate(plan) if mem for m in mem} | {(ch['sql'] or '', T[qi]['gold'], T[qi]['db']) for qi, (ch, mem) in enumerate(plan)})
        with ProcessPoolExecutor(20) as ex:
            PE = dict(ex.map(emj, pairs, chunksize=16)); GE = dict(ex.map(emj, gjobs, chunksize=16))
        same = lambda a, b, db: a == b or PE.get((min(a, b), max(a, b), db), False)
        c = Counter(); D = defaultdict(lambda: [[], []])
        for qi, (ch, mem) in enumerate(plan):
            t = T[qi]; new = ch
            if mem:
                cls = []
                for m in mem:
                    for C in cls:
                        if same(C[0]['sql'], m['sql'], t['db']): C.append(m); break
                    else: cls.append([m])
                cur = next((C for C in cls if any(x['sql'] == ch['sql'] for x in C)), None)
                best = max(cls, key=lambda C: (len(C), C is cur))
                if cur is not None and best is not cur and len(best) > len(cur):
                    new = S.stage2(best, t['db']); c['开火'] += 1
            e0, e1 = GE[(ch['sql'] or '', t['gold'], t['db'])], GE[(new['sql'] or '', t['gold'], t['db'])]
            c['EM 改对'] += e1 and not e0; c['EM 改错'] += e0 and not e1
            c['TS 改对'] += new['ok'] and not ch['ok']; c['TS 改错'] += ch['ok'] and not new['ok']
            D[t['did']][0].append(e0); D[t['did']][1].append(e1)
        im0 = sum(all(v[0]) for v in D.values()); im1 = sum(all(v[1]) for v in D.values())
        print(f'{sp}:' + ', '.join(f'{k} {v}' for k, v in c.items()) + f' | 整段 EM {im0}→{im1}(共 {len(D)} 段)', flush=True)


if __name__ == '__main__':
    main()
