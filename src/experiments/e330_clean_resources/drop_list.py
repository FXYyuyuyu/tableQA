#!/usr/bin/env python3
"""e330 步骤 4:示例池剔除清单(两数据集同规则，零 GPU)。selfver = gold 不可执行 + train 全量单链(e055fp)答案与 gold 原库执行不一致。
输出 drop_selfver_<ds>.json(transition._dk 规范键)与各类计数。"""
import json, os, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO); sys.path[:0] = ['src', 'src/experiments/e330_clean_resources']
from mtsql.data.loader import load_dialogues
from mtsql.planning.transition import _dk
from build_trust import RUNS, norm, run1
for ds in ('sparc', 'cosql'):
    Dl = load_dialogues(ds, 'train'); ref = {}
    for rn in RUNS[ds]:
        for l in open(f'src/runs/{rn}/traces.jsonl'):
            t = json.loads(l)
            ref.setdefault((t['db_id'], ' '.join(t['question'].split()), ' '.join(norm(t['gold']).lower().split())), t['pred_sql'] or '')
    rows = [(i, j, d['database_id'], d['interaction'][j]['utterance'], d['interaction'][j]['query'], ref.get((d['database_id'], ' '.join(d['interaction'][j]['utterance'].split()), ' '.join(norm(d['interaction'][j]['query']).lower().split())))) for i, d in enumerate(Dl) for j in range(len(d['interaction']))]
    with ProcessPoolExecutor(16) as ex: EX = dict(ex.map(run1, sorted({(ds, db, s) for _, _, db, _, g, r in rows for s in (norm(g), r) if s}), chunksize=32))
    c = Counter(); drop = []
    for i, j, db, q, g, r in rows:
        eg = EX.get((ds, db, norm(g))); er = EX.get((ds, db, r)) if r else None
        lab = '不可执行' if eg is None else ('无参照' if r is None else ('参照不可执行' if er is None else ('一致' if eg[0] == er[0] else '不一致')))
        c[lab] += 1; c[('首轮' if j == 0 else '追问') + lab] += 1
        if lab in ('不可执行', '不一致'): drop.append(_dk(q, g))
    json.dump(drop, open(f'src/experiments/e330_clean_resources/drop_selfver_{ds}.json', 'w'), ensure_ascii=False)
    print(ds, len(rows), dict(c), '剔除', len(drop), flush=True)
