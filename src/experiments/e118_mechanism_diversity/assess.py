#!/usr/bin/env python3
"""e118 机制多样性批次的判据评估(见 PREREG.md):对每条新路线,在现役 8 条池上增量加入,测
① 独有正解轮数(≥8)② 与现役 8 条的平均执行结果相同率(<70%)③ oracle 增量(≥+0.5)④ 加入后 QM-TS 不降。
另给全部候选的两两结果相同率,以及"现役 8 + 全部通过者"的池指标。"""
import json, os, sys, itertools
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e112_single_decision')
import ev as E

CH = json.load(open('/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e115/chan_eval.json', encoding='utf-8'))
NEW = ['e118a_plan2', 'e118b_rewrite', 'e118c_exechist', 'e118d_compedit', 'e117b_edit', 'e117a_linkprune']
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
BASE = [c['name'] for c in R[0]['cands']]
NAMES = BASE + NEW
SHORT = {'e055_retr_k6': 'e055·词面k6', 'e054_retrieval': 'e054·词面k4', 'e056_retr_k8': 'e056·词面k8',
         'e057_retr_embed': 'e057·向量k6', 'e005_full_qwen': 'e005·无示例(不展开)', 'e007_mult_qwen': 'e007·多重性(不展开)',
         'e020_think_iso_retrieval': 'e020·同构k2', 'NL_only': 'NL·仅问句历史', 'e117a_linkprune': 'e117a·链接前置',
         'e117b_edit': 'e117b·编辑式(不展开)', 'e118a_plan2': 'e118a·两步规划', 'e118b_rewrite': 'e118b·问题展开',
         'e118c_exechist': 'e118c·执行结果历史', 'e118d_compedit': 'e118d·编辑词表(展开)'}


def sj(a):
    sql, db = a
    e = E.executor.run(sql or '', db)
    if e.status != 'ok': return a, None
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, ((rows, len(cols)) if rows else ((), cols), cols)


SQ = [[c['sql'] or '' for c in r['cands']] + [CH[n]['sql'].get(str(t), '') for n in NEW] for t, r in enumerate(R)]
TS = [[bool(c['ts']) for c in r['cands']] + [bool(CH[n]['ts'].get(str(t), False)) for n in NEW] for t, r in enumerate(R)]
jobs = sorted({(SQ[t][i], R[t]['db_id']) for t in range(N) for i in range(len(NAMES))})
with ProcessPoolExecutor(max_workers=20) as ex:
    EX = dict(ex.map(sj, jobs, chunksize=64))
SIG = [[(EX[(SQ[t][i], R[t]['db_id'])] or (None, None))[0] for i in range(len(NAMES))] for t in range(N)]
COL = [[(EX[(SQ[t][i], R[t]['db_id'])] or (None, None))[1] for i in range(len(NAMES))] for t in range(N)]
FRM = [[float(E.SIGN @ E.form(SQ[t][i])) for i in range(len(NAMES))] for t in range(N)]
CUR = tuple(range(8))


def pick(t, sub):
    g = defaultdict(list)
    for i in sub:
        if SIG[t][i] is not None: g[SIG[t][i]].append(i)
    if not g: return sub[0]
    s = max(g, key=lambda s: (len(g[s]), -min(g[s]))); mem = g[s]
    if len(mem) < 2: return min(mem)
    lv = [i for i in mem if COL[t][i] is not None]
    if len(lv) >= 2:
        cc = Counter(COL[t][i] for i in lv); top = max(cc.items(), key=lambda kv: kv[1])[0]
        lv = [i for i in lv if COL[t][i] == top]
    else: lv = mem
    return max(lv, key=lambda i: (FRM[t][i], -i))


qm = lambda sub: 100 * sum(TS[t][pick(t, sub)] for t in range(N)) / N
orc = lambda sub: 100 * sum(any(TS[t][i] for i in sub) for t in range(N)) / N
base_qm, base_orc = qm(CUR), orc(CUR)
print(f'现役 8 条:QM-TS {base_qm:.2f},oracle {base_orc:.2f}\n')
print(f"{'路线':<22}{'单链':>7}{'独有正解':>9}{'与现役平均相同率':>17}{'oracle':>8}{'Δoracle':>9}{'加入后 QM-TS':>13}{'判定':>8}")
res = {}
for k, n in enumerate(NEW):
    i = 8 + k
    sub = CUR + (i,)
    solo = sum(1 for t in range(N) if TS[t][i] and not any(TS[t][j] for j in CUR))
    agr = 100 * sum(sum(1 for t in range(N) if SIG[t][i] is not None and SIG[t][i] == SIG[t][j]) / N for j in CUR) / 8
    o, q = orc(sub), qm(sub)
    ok = (solo >= 8) and (agr < 70) and (o - base_orc >= 0.5)
    res[n] = dict(solo=solo, agree=agr, oracle=o, d_oracle=o - base_orc, qm=q, d_qm=q - base_qm,
                  single=100 * sum(TS[t][i] for t in range(N)) / N, pass3=bool(ok), keep_qm=q >= base_qm)
    print(f'{SHORT[n]:<24}{res[n]["single"]:>7.2f}{solo:>9}{agr:>16.1f}%{o:>8.2f}{o-base_orc:>+9.2f}'
          f'{q:>10.2f}({q-base_qm:+.2f}){"过" if ok else "不过":>8}')
best = [8 + k for k, n in enumerate(NEW) if res[n]['pass3']]
if best:
    sub = CUR + tuple(best)
    print(f'\n现役 8 + 全部通过者({len(best)} 条:{[SHORT[NAMES[i]] for i in best]}):'
          f'QM-TS {qm(sub):.2f}(基线 {base_qm:.2f}),oracle {orc(sub):.2f}(基线 {base_orc:.2f})')
print('\n新路线之间的两两结果相同率:')
for a, b in itertools.combinations(range(8, len(NAMES)), 2):
    same = 100 * sum(1 for t in range(N) if SIG[t][a] is not None and SIG[t][a] == SIG[t][b]) / N
    bw = sum(1 for t in range(N) if not TS[t][a] and not TS[t][b] and SIG[t][a] == SIG[t][b])
    we = sum(1 for t in range(N) if not TS[t][a] or not TS[t][b])
    print(f'  {SHORT[NAMES[a]]:<20} ↔ {SHORT[NAMES[b]]:<20} 相同 {same:5.1f}%  同错 {100*bw/max(we,1):5.1f}%')
json.dump({k: v for k, v in res.items()}, open(os.path.join(HERE, 'assess.json'), 'w'), ensure_ascii=False, indent=1)
print('\n写出 assess.json')
