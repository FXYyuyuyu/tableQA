#!/usr/bin/env python3
"""e271:用部署栈逐轮决策记录,定位 dev 现役最优(e268 = 栈 X → EM6 → H1b)答错轮里"正确候选在哪一步被丢掉"。
重点 = 只错一轮的对话;也报全部答错轮。用法:locate.py [决策记录] [最终 TS 失败列表] [栈 X 提交] [最终提交]"""
import json, re, sys, os
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from first_error import ts
E = 'src/experiments/e271_stack_declog'
DL = json.load(open(sys.argv[1] if len(sys.argv) > 1 else f'{E}/declog_dev.json'))
FL = sys.argv[2] if len(sys.argv) > 2 else 'src/experiments/e160_shape_values/out/dev_ts_e268_B.txt'
XS = sys.argv[3] if len(sys.argv) > 3 else 'src/experiments/e236_pool_prev_hint/out/pred_e271_X.sql'
FS = sys.argv[4] if len(sys.argv) > 4 else 'src/experiments/e160_shape_values/out/pred_e268_B.sql'
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
CJ = json.load(open('src/experiments/e268_value_audit/chan_eval_r2p.json'))
CH = ['e241_e215d_e055fp_lessonfirst', 'e241_e139_plan2', 'e241_e139_edit', 'e241_e224d_e170_fix', 'e241_e139_e005', 'e241_e179d_opfirst_a7', 'e241_e142_chainrw_bankv2', 'e241_e224d_compedit_fix']
fa = {tuple(map(int, m)) for m in re.findall(r'EX fail\nid: (\d+)-(\d+)', open(FL).read())}
xs = [l.rstrip('\n') for l in open(XS) if l.strip()]; fs = [l.rstrip('\n') for l in open(FS) if l.strip()]
wrong = Counter(d for d, t in fa); one = {d for d, c in wrong.items() if c == 1}


def locate(q):
    d = DL[str(q)]; C = d['cands']; okc = [c for c in C if c['ok']]
    raw_ok = [bool(CJ[CH[c['slot']]]['ts'][str(q)]) for c in C]
    if bool(ts((xs[q], R[q]['gold'], R[q]['db_id']))): return '栈选对、EM 改写 / H1b 改坏'
    if not okc:
        if any(raw_ok): return '路由 / R4 把正确候选改错'
        return '池无正解'
    cg = {c['grp'] for c in okc}
    if d['win'] in cg:
        s2 = d.get('s2') or {}
        ap = s2.get('after_pref', d['stage2_in']); ac = s2.get('after_cols', ap)
        okslots = {c['slot'] for c in okc}
        if d.get('fb'): return '空结果回退:正确在胜簇但代表挑错'
        if not okslots & set(ap): return '簇内:R4 修复成员优先规则排除了正确者'
        if not okslots & set(ac): return '簇内:列名多数过滤排除了正确者'
        return '簇内:写法先验选了错误代表'
    if set(d.get('pruned', [])) & cg: return '正确簇被剪枝规则剪掉'
    if d.get('fb'): return '空结果回退改变分组'
    size = Counter(c['grp'] for c in C)
    best_c = max(size[g] for g in cg); wn = size[d['win']]
    if best_c == wn: return '平票:按槽号输'
    if best_c > wn: return '正确簇票更多却输(权重 / 剪枝后)'
    return f'正确簇少 {min(wn - best_c, 3)}{"+" if wn - best_c >= 3 else ""} 票'


for name, S in (('只错一轮的对话', [q for q, r in enumerate(R) if (int(r['dialog_id']), r['turn_id']) in fa and int(r['dialog_id']) in one]),
                ('全部答错轮', [q for q, r in enumerate(R) if (int(r['dialog_id']), r['turn_id']) in fa])):
    c = Counter(locate(q) for q in S); f0 = Counter(locate(q) for q in S if R[q]['turn_id'] == 0)
    print(f'== {name}:{len(S)} 轮')
    for k, v in c.most_common(): print(f'   {k}: {v}(首轮 {f0[k]})')
    if name.startswith('只错'):
        out = defaultdict(list)
        for q in S: out[locate(q)].append(q)
        json.dump(out, open(f'{E}/single_error_locate.json', 'w'), ensure_ascii=False)
print(f'现役最优只错一轮的对话 {len(one)} 段;错对话 {len(wrong)} 段 / 422')
