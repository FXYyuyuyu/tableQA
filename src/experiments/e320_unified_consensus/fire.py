#!/usr/bin/env python3
"""e320 作用面:三处 × full / sql,追问轮中 替换 / 撤答案 的链-轮比例与"任一链被撤"的轮比例。"""
import json, os
os.chdir('/data/fxy/workspace/text2sql-multiturn-GPT')
for tag in ('e320ds_f', 'e320ds_s', 'e320ts_f', 'e320ts_s', 'e320cs_f', 'e320cs_s'):
    runs = sorted(r for r in os.listdir('src/runs') if r.startswith(tag + '_'))
    if len(runs) != 8: print(tag, '运行数', len(runs)); continue
    rep = wh = tot = 0; anyw = {}
    for r in runs:
        for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l)
            if t['turn_id'] == 0: continue
            tot += 1; rep += bool(t.get('consensus_replaced')); wh += bool(t.get('withheld'))
            k = (t['dialog_id'], t['turn_id']); anyw[k] = anyw.get(k, False) or bool(t.get('withheld'))
    print(f'{tag:<10} 追问链-轮 替换 {100*rep/tot:.1f}% 撤答案 {100*wh/tot:.1f}% | 任一链被撤的追问轮 {100*sum(anyw.values())/len(anyw):.1f}%')
