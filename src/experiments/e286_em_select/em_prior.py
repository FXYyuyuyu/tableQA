#!/usr/bin/env python3
"""e287 稳健子簇内的 EM 写法先验(train 设计 / dev 参照):EM 先验分 = (不含 DISTINCT, 用 COUNT(*) 或无计数, 连接数少);
V0 = e286(写法多数,类内现役写法先验);V1 = 写法多数,类内改用 EM 先验;V2 = 先 EM 先验、写法类大小破平。都只在稳健子簇内选。"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e149_oracle_anatomy'),
                os.path.join(REPO, 'src/experiments/e280_subcluster'), os.path.join(REPO, 'src/experiments/e278_train_testsuite'), os.path.join(REPO, 'src/experiments/e286_em_select')]


def emj(a):
    import anatomy as A
    from eval.evaluation import Evaluator
    s1, s2, db = a
    try: return a, bool(Evaluator().eval_exact_match(A.parsed(s1, db), A.parsed(s2, db)))
    except Exception: return a, False


def emprior(s):
    l = ' ' + re.sub(r'\s+', ' ', (s or '').lower()) + ' '
    cnt = re.findall(r'count\s*\(([^)]*)\)', l)
    return ('distinct' not in l, all(x.strip() == '*' for x in cnt), -l.count(' join '))


def main():
    import em_class as EC
    import j5 as SUB
    for sp in ('train', 'dev'):
        S, T = EC.load(sp)
        plan = []
        for qi, t in enumerate(T):
            info = {}; ch = S.select(t, info=info); mem = None
            if 'win' in info:
                cands = [dict(c) for c in t['cands']]
                if t.get('route') and t['route']['sql']: cands[0] = dict(t['route'], slot=0)
                mem = [cands[j] for j in info['groups'][info['win']]]
                if len({m['sql'] for m in mem}) < 2: mem = None
            plan.append((ch, mem))
        jobs = [(qi, T[qi]['db'], sorted({m['sql'] for m in mem}), [c['sql'] for c in T[qi]['cands'] if c['sql']]) for qi, (ch, mem) in enumerate(plan) if mem]
        with ProcessPoolExecutor(20) as ex: SIG = dict(ex.map(SUB.work, jobs, chunksize=2))
        rob = [(ch, [m for m in mem if SIG[qi].get(m['sql']) == SIG[qi].get(ch['sql'])] if mem else None) for qi, (ch, mem) in enumerate(plan)]
        pairs = sorted({(min(a['sql'], b['sql']), max(a['sql'], b['sql']), T[qi]['db']) for qi, (ch, mem) in enumerate(rob) if mem for a in mem for b in mem if a['sql'] != b['sql']})
        gj = sorted({(m['sql'], T[qi]['gold'], T[qi]['db']) for qi, (ch, mem) in enumerate(rob) if mem for m in mem} | {(ch['sql'] or '', T[qi]['gold'], T[qi]['db']) for qi, (ch, mem) in enumerate(rob)})
        with ProcessPoolExecutor(20) as ex: PE = dict(ex.map(emj, pairs, chunksize=16)); GE = dict(ex.map(emj, gj, chunksize=16))
        same = lambda a, b, db: a == b or PE.get((min(a, b), max(a, b), db), False)
        res = defaultdict(Counter); IM = defaultdict(lambda: defaultdict(list))
        for qi, (ch, mem) in enumerate(rob):
            t = T[qi]; pick = {'V0': ch, 'V1': ch, 'V2': ch}
            if mem and len({m['sql'] for m in mem}) >= 2:
                cls = []
                for m in mem:
                    for C in cls:
                        if same(C[0]['sql'], m['sql'], t['db']): C.append(m); break
                    else: cls.append([m])
                cur = next((C for C in cls if any(x['sql'] == ch['sql'] for x in C)), None)
                best = max(cls, key=lambda C: (len(C), C is cur))
                if cur is not None and best is not cur and len(best) > len(cur):
                    pick['V0'] = S.stage2(best, t['db']); pick['V1'] = max(best, key=lambda m: (emprior(m['sql']), -m['slot']))
                else:
                    pick['V1'] = max(cur or [ch], key=lambda m: (emprior(m['sql']), -m['slot'])) if cur else ch
                pick['V2'] = max(mem, key=lambda m: (emprior(m['sql']), len(next(C for C in cls if m in C)), -m['slot']))
                if emprior(pick['V2']['sql']) == emprior(ch['sql']) and len(next(C for C in cls if pick['V2'] in C)) <= len(cur or [ch]): pick['V2'] = ch
            e0 = GE[(ch['sql'] or '', t['gold'], t['db'])]
            for v, p in pick.items():
                e1 = GE.get((p['sql'] or '', t['gold'], t['db']), e0)
                r = res[v]; r['开火'] += p['sql'] != ch['sql']; r['EM 改对'] += e1 and not e0; r['EM 改错'] += e0 and not e1
                r['TS 改对'] += p['ok'] and not ch['ok']; r['TS 改错'] += ch['ok'] and not p['ok']
                IM[v][t['did']].append(e1)
            IM['base'][t['did']].append(e0)
        line = f'== {sp}:整段 EM 现役 {sum(all(v) for v in IM["base"].values())}'
        print(line)
        for v in ('V0', 'V1', 'V2'):
            print(f'   {v}:' + ', '.join(f'{k} {x}' for k, x in res[v].items()) + f' | 整段 EM {sum(all(x) for x in IM[v].values())}', flush=True)


if __name__ == '__main__':
    main()
