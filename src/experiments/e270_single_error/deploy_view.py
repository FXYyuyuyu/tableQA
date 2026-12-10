#!/usr/bin/env python3
"""e270:dev 现役部署(e241 em6 + H1b)只错一轮的 115 段 —— 用部署栈实际候选(chan_eval,已含 R1/R2)按结果签名分簇:
那一轮正解所在簇票数 vs 提交所在簇票数;并按提交簇票数分层。"""
import json, re, sys, os
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
fa = {tuple(map(int, m)) for m in re.findall(r'EX fail\nid: (\d+)-(\d+)', open('src/experiments/e160_shape_values/out/dev_ts_e263_A.txt').read())}
sub = [l.rstrip('\n') for l in open('src/experiments/e160_shape_values/out/pred_e263_A.sql') if l.strip()]
CJ = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
CH = ['e241_e215d_e055fp_lessonfirst', 'e241_e139_plan2', 'e241_e139_edit', 'e241_e224d_e170_fix', 'e241_e139_e005', 'e241_e179d_opfirst_a7', 'e241_e142_chainrw_bankv2', 'e241_e224d_compedit_fix']
wrong = Counter(d for d, t in fa); one = {d for d, c in wrong.items() if c == 1}
c = Counter()
for q, r in enumerate(R):
    k = (int(r['dialog_id']), r['turn_id'])
    if k not in fa or k[0] not in one: continue
    db = r['db_id']; S = [CJ[ch]['sql'][str(q)] for ch in CH]; OK = [bool(CJ[ch]['ts'][str(q)]) for ch in CH]
    sig = [SR.sig(s or '', db, 'sparc') for s in S]; ss = SR.sig(sub[q] or '', db, 'sparc')
    grp = defaultdict(list)
    for i, s in enumerate(sig):
        if s is not None: grp[s].append(i)
    nsub = len(grp.get(ss, [])); ncor = max((len(v) for s, v in grp.items() if any(OK[i] for i in v)), default=0)
    band = '池无正解' if not any(OK) else ('正解与提交同簇(簇内代表挑错)' if ss in grp and any(OK[i] for i in grp[ss]) else
                                       ('正解票 ≥ 提交票' if ncor >= nsub else f'正解少 {min(nsub - ncor, 3)}{"+" if nsub - ncor >= 3 else ""} 票'))
    c[band] += 1; c[('轮', '首轮' if k[1] == 0 else '追问', band)] += 1
print(f'dev 部署:只错一轮 {len(one)} 段')
for b in ['池无正解', '正解与提交同簇(簇内代表挑错)', '正解票 ≥ 提交票', '正解少 1 票', '正解少 2 票', '正解少 3+ 票']:
    print(f'  {b}: {c[b]}(首轮 {c[("轮", "首轮", b)]} / 追问 {c[("轮", "追问", b)]})')
