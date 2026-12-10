#!/usr/bin/env python3
"""e330 步骤 2:train gold 的确定性可疑标记(两数据集同规则，零 GPU):
X = 规范化(`! =`→`!=`)后仍不可执行;U = 含本段至今问句里找不到依据的字面值(e326 ground_core.UG,数词 / 序数词算有依据)。
另报：现有经验库(e212 bank_full,SParC 与 CoSQL 共用)与改写示例库(e142 bank_v2)中命中这两类的条数。输出 flags_<ds>.json。"""
import json, os, re, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO); sys.path[:0] = ['src', 'src/experiments/e326_cosql_train_mirror', 'src/experiments/e330_clean_resources']
from mtsql.data.loader import load_dialogues
import ground_core as GC
from build_trust import norm, run1

if __name__ == '__main__':
    for ds in ('sparc', 'cosql'):
        Dl = load_dialogues(ds, 'train'); rows = []
        for i, d in enumerate(Dl):
            qs = [t['utterance'] for t in d['interaction']]
            for j, t in enumerate(d['interaction']):
                rows.append((i, j, d['database_id'], t['utterance'], norm(t['query']), ' '.join(qs[:j + 1])))
        with ProcessPoolExecutor(16) as ex: EX = dict(ex.map(run1, sorted({(ds, r[2], r[4]) for r in rows}), chunksize=32))
        out = {}; c = Counter()
        for i, j, db, q, g, ctx in rows:
            x = EX.get((ds, db, g)) is None; u = GC.UG(g, ctx)[0] > 0
            out[f'{i}|{j}'] = dict(q=q, gold=g, X=x, U=u, first=j == 0)
            c['n'] += 1; c['X'] += x; c['U'] += u; c['X|U'] += x or u; c['首轮 X|U'] += (x or u) and j == 0; c['首轮'] += j == 0
        json.dump(out, open(f'src/experiments/e330_clean_resources/flags_{ds}.json', 'w'), ensure_ascii=False)
        print(f"{ds} train gold {c['n']}:不可执行 {c['X']} ({100*c['X']/c['n']:.1f}%) | 无依据字面值 {c['U']} ({100*c['U']/c['n']:.1f}%) | 任一 {c['X|U']} ({100*c['X|U']/c['n']:.1f}%);首轮 {c['首轮 X|U']}/{c['首轮']}", flush=True)
        key = {(v['q'], v['gold']) for v in out.values() if v['X'] or v['U']}
        keyq = {v['q'] for v in out.values() if v['X'] or v['U']}
        for bank, fq, fg in (('src/experiments/e212_full_bank/bank_full.jsonl', 'q', 'gold'), ('src/experiments/e142_hard_rewrite/bank_v2.jsonl', 'cur_q', 'gold')):
            B = [json.loads(l) for l in open(bank)]
            hit = sum((b[fq], norm(b[fg])) in key or b[fq] in keyq for b in B)
            print(f'   {os.path.basename(os.path.dirname(bank))}/{os.path.basename(bank)} {len(B)} 条，命中 {hit}', flush=True)
