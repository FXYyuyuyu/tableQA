#!/usr/bin/env python3
"""e258 首轮专项诊断。dev:部署答案(8B e241+EM6+H1b)首轮;train:共识池(e247t5)简化多数票首轮。
报:首轮正确率、pass@8、单链均值、最大簇票数分布与各层正确率;答错轮按"池里有无正解 / 正解票数"分层;
答错轮相对 gold 的成分差(opdiff:S 投影 / J 连表 / W 条件 / A 聚合 / G 分组 / O 排序 / N 嵌套 / SET);
投影类细分(预测多列 / 少列 / * 对列名 / 列名对 * / 列不同)。用法:first_turn.py train|dev"""
import json, os, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e248_ops_check', 'src/experiments/e249_how_oracle',
                'src/experiments/e158_calibration_hints']
SPLIT = sys.argv[1] if len(sys.argv) > 1 else 'train'
sys.argv = sys.argv[:1] + [SPLIT]
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR, opdiff as O, proj_j5 as PJ
from h1_rule import rewrite as h1b

CH = {'train': ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit'],
      'dev': ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']}[SPLIT]
TAG = {'train': 'e247t5', 'dev': 'e241'}[SPLIT]
T = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{TAG}_{r}/traces.jsonl'))} for r in CH]
keys = sorted(T[0], key=lambda k: (int(k[0]), k[1])); n = len(keys)
OK = json.load(open(f'src/experiments/e258_turn_depth/ok_{TAG}.json')) if os.path.exists(f'src/experiments/e258_turn_depth/ok_{TAG}.json') else None
if OK is None:
    import traj_j5 as TJ  # noqa
ok = {(c, k): bool(OK[c * n + q]) for c in range(8) for q, k in enumerate(keys)}
f0 = [k for k in keys if k[1] == 0]
S = {(c, k): SR.sig(T[c][k]['pred_sql'] or '', T[c][k]['db_id'], 'sparc') for c in range(8) for k in f0}
if SPLIT == 'dev':
    R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
    by = defaultdict(dict)
    for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
    lines = [l.rstrip('\n') for l in open('src/experiments/e242_first_em/pred_e241_em6.sql')]; it = iter(lines); dep = []
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): dep.append(next(it))
    SUB = {(str(r['dialog_id']), r['turn_id']): h1b(s, r['question'], True) or s for s, r in zip(dep, R)}
    sys.path.insert(0, 'src/experiments/e163_first_error'); from first_error import ts
    okd = {k: bool(ts((SUB[k], T[0][k]['gold'], T[0][k]['db_id']))) for k in f0}
else:
    SUB, okd = {}, {}
st = Counter(); band = Counter(); comp = Counter(); pshape = Counter(); maxv = Counter(); maxv_ok = Counter()
for k in f0:
    grp = {}
    for c in range(8):
        if S[(c, k)] is not None: grp.setdefault(S[(c, k)], []).append(c)
    w = max(grp, key=lambda x: (len(grp[x]), -min(grp[x]))) if grp else None
    v = min(grp[w]) if w else 0; mv = len(grp[w]) if w else 0
    sub_sql = SUB.get(k, T[v][k]['pred_sql']); sub_ok = okd.get(k, ok[(v, k)])
    st['n'] += 1; st['对'] += sub_ok; st['pass8'] += any(ok[(c, k)] for c in range(8)); st['单链'] += sum(ok[(c, k)] for c in range(8)) / 8
    maxv[mv] += 1; maxv_ok[mv] += sub_ok
    if sub_ok: continue
    cv = max((len(g) for s, g in grp.items() if any(ok[(c, k)] for c in g)), default=0)
    band['池无正解' if cv == 0 else ('正解 ≥ 胜者票' if cv >= mv else f'正解少 {mv - cv} 票' if mv - cv <= 2 else '正解少 ≥3 票')] += 1
    L = O.diff(O.comp(T[0][k]['gold']), O.comp(sub_sql)) or {'解析失败'}
    comp.update(L)
    if L <= {'S', 'A', 'SAME'}:
        g, p = PJ.proj(T[0][k]['gold']), PJ.proj(sub_sql)
        if g is None or p is None: pshape['解析失败'] += 1
        elif '*' in g and '*' not in p: pshape['gold *、预测列名'] += 1
        elif '*' in p and '*' not in g: pshape['预测 *、gold 列名'] += 1
        elif p > g: pshape['预测多列'] += 1
        elif p < g: pshape['预测少列'] += 1
        else: pshape['列不同 / 聚合不同'] += 1
N = st['n']
print(f'== {SPLIT} 首轮 {N}:提交答案对 {100*st["对"]/N:.2f}%  pass@8 {100*st["pass8"]/N:.2f}%  单链均 {100*st["单链"]/N:.2f}%')
print('   最大簇票数分布(轮数 / 该层提交正确率):', ', '.join(f'{v}票 {maxv[v]}/{100*maxv_ok[v]/maxv[v]:.0f}%' for v in sorted(maxv)))
print(f'   答错 {N - st["对"]} 轮:', dict(band.most_common()))
print('   答错轮成分差(可多个):', dict(comp.most_common()))
print('   其中只差投影/聚合的细分:', dict(pshape.most_common()))
