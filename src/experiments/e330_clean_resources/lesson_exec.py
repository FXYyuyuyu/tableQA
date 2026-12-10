#!/usr/bin/env python3
"""e330 步骤 7:经验库条目来源核查(零 GPU)。每条教训的 错 SQL 与 gold 在原库执行:
不可执行 / 结果全同(原库上分不开，多为写法或值域巧合)/ 仅重数不同 / 结果不同;另标 gold 外键矛盾(gold_fk)。"""
import json, os, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO); sys.path[:0] = ['src', 'src/experiments/e330_clean_resources']
from build_trust import norm, run1
from mtsql.planning.transition import _dk
D = 'src/experiments/e330_clean_resources'
FK = json.load(open(f'{D}/gold_fk_sparc.json'))
if __name__ == '__main__':
    out = {}
    for f in ('bank_conv', 'bank_sem'):
        B = [json.loads(l) for l in open(f'{D}/{f}.jsonl')]
        jobs = sorted({('sparc', b['db'], norm(s)) for b in B for s in (b['gold'], b['wrong']) if s})
        with ProcessPoolExecutor(16) as ex: EX = dict(ex.map(run1, jobs, chunksize=32))
        c = Counter()
        for b in B:
            g, w = EX.get(('sparc', b['db'], norm(b['gold']))), EX.get(('sparc', b['db'], norm(b['wrong'])))
            lab = ('gold不可执行' if g is None else '错不可执行' if w is None else '结果全同' if g[0] == w[0]
                   else '仅重数不同' if set(g[0]) == set(w[0]) else '结果不同')
            if any(x in ('taut', 'contra') for x in FK.get(_dk(b['q'], b['gold']), [])): lab += '+gold外键错'
            c[lab] += 1; out[_dk(b['q'], b['gold']) + '\x1e' + b['lesson'][:80]] = lab
        print(f, len(B), dict(sorted(c.items(), key=lambda x: -x[1])), flush=True)
    json.dump(out, open(f'{D}/lesson_exec.json', 'w'), ensure_ascii=False)
