#!/usr/bin/env python3
"""e325 步骤 9:投影"带旧列"习惯的自洽度(只用 gold,train/dev 四个划分)。
情形 = 追问换投影且上一轮 gold 是非聚合投影：gold 是否保留上一轮投影列(带旧列率);按问句是否含指代词 / "each" / "update this list|also|too|as well|include|along with" 分组。"""
import os, sys, re
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src']; sys.path.insert(0, 'src/experiments/e324_result_ref')
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
from clause_diag import parts
AGG = re.compile(r'\b(count|sum|avg|min|max)\s*\(')
ADD = re.compile(r"\b(also|too|as well|include|including|along with|in addition|update (this|the) list|add)\b", re.I)
REF = re.compile(r"\b(these|those|them|they|their|its|each of)\b", re.I)
for ds in ('sparc', 'cosql'):
    for sp in ('train', 'dev'):
        c = Counter()
        for d in load_dialogues(ds, sp):
            it = d['interaction']
            for j in range(1, len(it)):
                g, gp = parts(it[j]['query']), parts(it[j - 1]['query'])
                if not g or not gp or 'compound' in g or 'compound' in gp: continue
                if g['sel'] == gp['sel'] or any(AGG.search(x) or x == '*' for x in gp['sel']): continue
                if AGG.search(' '.join(g['sel'])): continue
                q = it[j]['utterance']; grp = '加列词' if ADD.search(q) else ('指代' if REF.search(q) else '其他')
                keep = bool(g['sel'] & gp['sel'])
                c[grp] += 1; c[grp + '·带'] += keep
        print(f'{ds} {sp}: ' + ' | '.join(f'{k} {c[k]} 带旧列 {100*c[k+"·带"]/max(1,c[k]):.0f}%' for k in ('加列词', '指代', '其他')))
