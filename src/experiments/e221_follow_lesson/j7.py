#!/usr/bin/env python3
"""e221 J7:同一 dev 追问轮在 e218 / F0b / F1 / F2 下注入的经验块(其余提示与 e215 / e218 相同,只有这一块不同)。"""
import json, os, sys
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.gen.structured import _lesson_block
from mtsql.data.loader import load_dialogues
D = load_dialogues('sparc', 'dev'); d = D[int(sys.argv[1]) if len(sys.argv) > 1 else 3]; it = d['interaction']; j = 1
pq, q = it[j - 1]['utterance'], it[j]['utterance']
print(f'库 {d["database_id"]};上一问:{pq};本问:{q}\n')
E = 'src/experiments/e221_follow_lesson'
for name, path, b in (('e218(原库,不分桶)', 'src/experiments/e216_first_bank/bank_follow.jsonl', False),
                      ('F0b(原库,分桶)', 'src/experiments/e216_first_bank/bank_follow.jsonl', True),
                      ('F1(上下文无关,分桶)', f'{E}/bank_follow_free.jsonl', True), ('F2(转移形态,分桶)', f'{E}/bank_follow_trans.jsonl', True)):
    print(f'===== {name}\n' + _lesson_block(path, d['database_id'], pq, q, 3, bucket=b))
