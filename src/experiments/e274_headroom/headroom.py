#!/usr/bin/env python3
"""e274 剩余空间核算(零 GPU,dev,现役最优 e268 = 栈 X(R2_PREC)→ EM6 → H1b)。
(1) EM 写法差距:执行对(TS)但 EM 错的轮 / 段;只靠"写法改成 gold 风格"就能拿到 IM-EM 的段;不匹配成分(官方 partial match)。
(2) 跨模型覆盖(全部轮):8B 池 pass@8 vs 加 4B / 14B / gpt-oss 池后 pass@16,及混合池简化数票(诊断,多模型总参数另议)。
(3) 生成墙构成:现役答错且 8B 池无正解的轮,在全部历史 dev 运行(排除用过 gold 提示的运行)里有没有被答对过,按成分差分类。"""
import json, os, re, sys, glob
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e184_sync_gate', 'src/experiments/e248_ops_check']
sys.argv = sys.argv[:1] + ['dev']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import anatomy as A
from eval.evaluation import Evaluator
import sync_run as SR, opdiff as O
OUT = 'src/experiments/e160_shape_values/out'
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
lines = [l.rstrip('\n') for l in open(f'{OUT}/pred_e268_B.sql', encoding='utf-8')]; it = iter(lines); PRED = []
for i in range(max(by) + 1):
    if i > 0: next(it)
    for j in sorted(by.get(i, {})): PRED.append(next(it))
fails = lambda p: {tuple(map(int, m)) for m in re.findall(r'EX fail\nid: (\d+)-(\d+)', open(p).read())}
TSF, EXF = fails(f'{OUT}/dev_ts_e268_B.txt'), fails(f'{OUT}/dev_ex_e268_B.txt')
EV = Evaluator()
K = [(int(r['dialog_id']), r['turn_id']) for r in R]
TS = [k not in TSF for k in K]; EX = [k not in EXF for k in K]
EM, PART = [], []
for s, r in zip(PRED, R):
    try:
        p, g = A.parsed(s, r['db_id']), A.parsed(r['gold'], r['db_id'])
        EM.append(bool(EV.eval_exact_match(p, g))); PART.append(EV.eval_partial_match(p, g))
    except Exception:
        EM.append(False); PART.append(None)
nd = len(by)
print(f'现役最优 e268:QM-EM {100*sum(EM)/len(R):.2f}  QM-TS {100*sum(TS)/len(R):.2f}  QM-EX {100*sum(EX)/len(R):.2f}(EM 为本脚本逐轮重算)')
D = defaultdict(list)
for q, k in enumerate(K): D[k[0]].append(q)
imem = sum(all(EM[q] for q in v) for v in D.values()); imts = sum(all(TS[q] for q in v) for v in D.values())
form = [d for d, v in D.items() if not all(EM[q] for q in v) and all(TS[q] or EM[q] for q in v)]   # EM 错的轮都执行正确
form1 = [d for d in form if sum(not EM[q] for q in D[d]) == 1]
print(f'(1) 执行对但 EM 错的轮 {sum(t and not e for t, e in zip(TS, EM))}(首轮 {sum(t and not e for t, e, k in zip(TS, EM, K) if k[1] == 0)});'
      f'IM-EM {100*imem/nd:.2f}({imem} 段),IM-TS {100*imts/nd:.2f}')
print(f'    只差写法的段(EM 错的轮全都执行正确){len(form)} 段,其中只差 1 轮 {len(form1)} 段 ⇒ 全部改成 gold 写法 IM-EM 上限 +{100*len(form)/nd:.2f}(Rose-20B 52.40 需 +{52.40*nd/100-imem:.0f} 段)')
comp = Counter()
for t, e, pm in zip(TS, EM, PART):
    if t and not e and pm:
        bad = [k for k in ('select', 'where', 'group', 'order', 'and/or', 'IUEN', 'keywords') if pm.get(k, {}).get('f1', 1) < 1]
        comp['+'.join(bad) or '其他(成分都匹配,如 FROM / 连接)'] += 1
print('    执行对但 EM 错的不匹配成分:', dict(comp.most_common(12)))
# (2) 跨模型覆盖
CJ = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
CH = ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']
POOLS = {'8B': [f'e241_{c}' for c in CH], '4B': [f'q4bs5_q4b_{c}' for c in CH], '14B': [f'q14bs5_q14b_{c}' for c in CH], 'gpt-oss': [f'oss3s5_oss3_{c}' for c in CH]}
okp = lambda runs, q: any(CJ[r]['ts'][str(q)] for r in runs)
n = len(R); f0 = [q for q, k in enumerate(K) if k[1] == 0]; fu = [q for q, k in enumerate(K) if k[1] > 0]
p8 = {b: sum(okp(v, q) for q in range(n)) for b, v in POOLS.items()}
print('(2) 各基座池 pass@8:', ' '.join(f'{b} {100*x/n:.2f}' for b, x in p8.items()))
from concurrent.futures import ProcessPoolExecutor
def _sg(a):
    """同 sync_run.sig 的执行签名(原库),加 5 秒超时(超时记为执行失败)。"""
    import sqlite3, time
    sql, db = a
    try:
        con = sqlite3.connect(f'file:data/sparc/database/{db}/{db}.sqlite?mode=ro', uri=True); con.text_factory = lambda b: str(b, 'utf-8', 'ignore')
        t0 = time.time(); con.set_progress_handler(lambda: 1 if time.time() - t0 > 5 else 0, 10000)
        rows = con.execute(sql or '').fetchall(); con.close()
    except Exception: return a, None
    if not rows: return a, ()
    cols = sorted(zip(*rows), key=lambda c: sorted(map(repr, c)))
    return a, tuple(sorted(map(repr, zip(*cols))))
_jobs = sorted({(CJ[r]['sql'][str(q)], R[q]['db_id']) for v in POOLS.values() for r in v for q in range(len(R))})
with ProcessPoolExecutor(20) as _ex: SIG = dict(_ex.map(_sg, _jobs, chunksize=8))
def sig(r, q): return SIG[(CJ[r]['sql'][str(q)], R[q]['db_id'])]
def vote(runs, q):
    g = defaultdict(list)
    for i, r in enumerate(runs):
        s = sig(r, q)
        if s is not None: g[s].append(i)
    if not g: return CJ[runs[0]]['ts'][str(q)]
    w = max(g, key=lambda s: (len(g[s]), -min(g[s]))); return CJ[runs[min(g[w])]]['ts'][str(q)]
def imv(ok):
    return 100 * sum(all(ok[q] for q in v) for v in D.values()) / nd
b8 = [vote(POOLS['8B'], q) for q in range(n)]
print(f'    8B 池简化数票 QM {100*sum(b8)/n:.2f} 整段 {imv(b8):.2f}')
for x in ('4B', '14B', 'gpt-oss'):
    both = POOLS['8B'] + POOLS[x]; pk = sum(okp(both, q) for q in range(n))
    only = sum(okp(POOLS[x], q) and not okp(POOLS['8B'], q) for q in range(n))
    v16 = [vote(both, q) for q in range(n)]
    # 8B 六链 + 对方两条最强链(按对方单链 dev 准确率;仅诊断)
    best2 = sorted(POOLS[x], key=lambda r: -sum(CJ[r]['ts'].values()))[:2]
    mix = [POOLS['8B'][i] for i in (0, 1, 3, 4, 5, 6)] + best2
    vm = [vote(mix, q) for q in range(n)]
    print(f'    8B+{x}:pass@16 {100*pk/n:.2f}(+{100*(pk-p8["8B"])/n:.2f};{x} 独有正解 {only} 轮)| 16 链数票 QM {100*sum(v16)/n:.2f} 整段 {imv(v16):.2f}'
          f' | 8B 六链 + {x} 最强两链 QM {100*sum(vm)/n:.2f} 整段 {imv(vm):.2f}')
# (3) 生成墙
def clean(run):
    p = f'src/runs/{run}/config.yaml'
    if not os.path.exists(p): return True
    c = open(p).read()
    return not re.search(r"^(oracle_[a-z_]+|first_skel_ref|gold_[a-z_]+):\s*(?!''|false|0\s*$|$)\S", c, re.M)
ALLR = [r for r in CJ if clean(r) and not r.startswith(('e248', 'e249'))]
print(f'(3) 历史 dev 运行 {len(CJ)} 个,排除 gold 提示后 {len(ALLR)} 个')
CJ2 = json.load(open('src/experiments/e268_value_audit/chan_eval_r2p.json'))
pool = [f'e241_{c}' for c in CH]
wrong = [q for q in range(n) if not TS[q]]
nop = [q for q in wrong if not any(CJ2[r]['ts'][str(q)] for r in pool)]
ever = [q for q in nop if any(CJ[r]['ts'].get(str(q)) for r in ALLR)]
single = {d for d, v in D.items() if sum(not TS[q] for q in v) == 1}
print(f'    现役答错 {len(wrong)} 轮;8B 池无正解 {len(nop)}(只错一轮的对话中 {sum(K[q][0] in single for q in nop)});'
      f'其中历史任一运行答对过 {len(ever)}(只错一轮的对话中 {sum(K[q][0] in single for q in ever)})')
def kind(q):
    L = O.diff(O.comp(R[q]['gold']), O.comp(PRED[q])) or {'?'}
    L = {x.rstrip('+-~') for x in L} - {'SAME'}
    return '只差投影' if L <= {'S', 'A'} else ('+'.join(sorted(L)) if len(L) == 1 else '多处')
for nm, S in (('历史答对过', ever), ('从未答对', [q for q in nop if q not in ever])):
    c = Counter(kind(q) for q in S)
    print(f'    {nm} {len(S)} 轮(首轮 {sum(K[q][1] == 0 for q in S)}):', dict(c.most_common(8)))
hit = Counter()
for q in ever:
    for r in ALLR:
        if CJ[r]['ts'].get(str(q)): hit[r] += 1
print('    答对"池无正解"轮最多的历史运行:', hit.most_common(8))
