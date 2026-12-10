#!/usr/bin/env python3
"""e275 J5(train 定、dev 参照):(i) gold 自身会被 J1 / S1 改写的比例(gold 风格是否本就"最小连接 / 用 *");
(ii) 候选(train = e273 复刻池 8 链,dev = 现役最优最终提交)开火数、EM 改对 / 改错、执行结果(原库)恒等。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e275_em_canon']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import rules as RU
from mtsql.data.loader import load_dialogues


def emj(a):
    import anatomy as A
    from eval.evaluation import Evaluator
    s, g, db = a
    try: return bool(Evaluator().eval_exact_match(A.parsed(s, db), A.parsed(g, db)))
    except Exception: return False


def apply(a):
    s, db = a
    out = {}
    for nm, f in (('J1', RU.j1), ('S1', RU.s1)):
        try: out[nm] = f(s, db)
        except Exception: out[nm] = None
    return a, out


G = [(t['query'], d['database_id']) for d in load_dialogues('sparc', 'train') for t in d['interaction']]
with ProcessPoolExecutor(20) as ex: GR = dict(ex.map(apply, G, chunksize=32))
print(f'train gold {len(G)} 条:会被 J1 改写 {sum(GR[g]["J1"] is not None for g in G)}({100*sum(GR[g]["J1"] is not None for g in G)/len(G):.2f}%),'
      f'会被 S1 改写 {sum(GR[g]["S1"] is not None for g in G)}({100*sum(GR[g]["S1"] is not None for g in G)/len(G):.2f}%)')
T = json.load(open('src/experiments/e273_select_train/cache_train.json'))
C = sorted({(c['sql'], t['db']) for t in T for c in t['cands'] if c['sql']})
with ProcessPoolExecutor(20) as ex: CR = dict(ex.map(apply, C, chunksize=16))
for nm in ('J1', 'S1'):
    jobs = sorted({(c['sql'], t['gold'], t['db']) for t in T for c in t['cands'] if c['sql'] and CR[(c['sql'], t['db'])][nm]} |
                  {(CR[(c['sql'], t['db'])][nm], t['gold'], t['db']) for t in T for c in t['cands'] if c['sql'] and CR[(c['sql'], t['db'])][nm]})
    with ProcessPoolExecutor(20) as ex: EM = dict(zip(jobs, ex.map(emj, jobs, chunksize=8)))
    cnt = Counter()
    for t in T:
        for c in t['cands']:
            n = c['sql'] and CR[(c['sql'], t['db'])][nm]
            if not n: continue
            a, b = EM[(c['sql'], t['gold'], t['db'])], EM[(n, t['gold'], t['db'])]
            cnt['改对' if b and not a else '改错' if a and not b else '都对' if a else '都错'] += 1
    print(f'train 候选(8 链 × {len(T)} 轮){nm} 开火 {sum(cnt.values())}:EM {dict(cnt)}')
