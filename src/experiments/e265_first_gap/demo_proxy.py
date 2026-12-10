#!/usr/bin/env python3
"""e264/e266 零 GPU 代理(train 镜像集首轮,同库示例排除):初版 = e260 同引擎基线首轮输出(两阶段的第一遍与之逐字相同)。
比较 原检索 / 骨架 Jaccard 重排(e264)/ Role-State 同构(e266)的前 6 个示例:与目标 gold 角色向量相同的比例、与目标 gold 骨架相同的比例;
按初版对错分层(初版错时同构示例会强化初版结构)。"""
import json, os, sys
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import mtsql.planning.transition as TR
from mtsql.state.rolestate import vector as rv
OK = set()
lab = json.load(open('src/experiments/e193_baserate/nd_labels_train.json')) if os.path.exists('src/experiments/e193_baserate/nd_labels_train.json') else None
idx = TR.TransitionIndex('sparc')
for chain, embed in (('e055fp', False), ('e170', True)):
    T = [t for t in map(json.loads, open(f'src/runs/e260t_base_{chain}/traces.jsonl')) if t['turn_id'] == 0]
    agg = {m: [0, 0, 0] for m in ('orig', 'jac', 'role')}; n = 0
    for t in T:
        TR._TLS.exclude_db = t['db_id']; g = rv(t['gold']); gs = TR.skeletonize(t['gold'])
        res = {}
        TR._TLS.first_skel_mode = 'jaccard'
        res['orig'] = idx.retrieve_first(t['question'], 6, embed=embed)
        res['jac'] = idx.retrieve_first(t['question'], 6, embed=embed, skel_ref=t['pred_sql'])
        TR._TLS.first_skel_mode = 'role'
        res['role'] = idx.retrieve_first(t['question'], 6, embed=embed, skel_ref=t['pred_sql'])
        n += 1
        for m, ex in res.items():
            agg[m][0] += sum(rv(e['cur_sql']) == g for e in ex) / max(len(ex), 1)
            agg[m][1] += sum(TR.skeletonize(e['cur_sql']) == gs for e in ex) / max(len(ex), 1)
            agg[m][2] += rv(t['pred_sql']) == g
    print(f'{chain}(n={n},初版角色向量 = gold 的 {100*agg["orig"][2]/n:.1f}%):' +
          ' | '.join(f'{m} 示例角色同 gold {100*a/n:.1f}% 骨架同 gold {100*b/n:.1f}%' for m, (a, b, _) in agg.items()))
