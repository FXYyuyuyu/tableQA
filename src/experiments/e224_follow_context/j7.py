#!/usr/bin/env python3
"""e224 J5 / J7:dev 追问轮(e215d 历史)上 P / B1 / H 三种提示与 e215 的差异;B1 覆盖面(检索到的示例中挂上教训的比例)。"""
import json, os, re, sys, difflib
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
from mtsql.pipeline.runner import _result_preview
BANK = 'src/experiments/e216_first_bank/bank_follow.jsonl'
T = {(t['dialog_id'], t['turn_id']): t for t in (json.loads(l) for l in open('src/runs/e215d_e055fp_lessonfirst/traces.jsonl'))}
def prompter(**kw):
    c = RunConfig.from_yaml('src/experiments/e218_follow_bank/dev_e055fp.yaml'); c.lesson_bank_follow = ''
    for a, b in kw.items(): setattr(c, a, b)
    return make_prompter(c)
P0, PP, PB, PH = prompter(), prompter(lesson_bank_follow=BANK, lesson_follow_random=True), prompter(lesson_attach=BANK), prompter()
def inter(d, j, res=False):
    I = [{'utterance': T[(d, i)]['question'], 'query': re.sub(r'(?s)^.*</think>', '', T[(d, i)]['response']).strip()} for i in range(j)]
    I.append({'utterance': T[(d, j)]['question']})
    if res: I[-1]['_res'] = _result_preview(T[(d, j - 1)]['pred_sql'], T[(d, j)]['db_id'], 'sparc')
    return I
n = hit = 0
for (d, j), t in T.items():
    if j == 0: continue
    c = PB.build(t['db_id'], inter(d, j))[-1]['content']
    n += c.count('Correct SQL:'); hit += c.count('A system once got this follow-up wrong')
print(f'B1 覆盖:dev 追问轮检索到的转移示例 {n} 条,挂上教训 {hit}({100*hit/n:.1f}%)')
d, j = sys.argv[1] if len(sys.argv) > 1 else '7', 1
a = P0.build(T[(d, j)]['db_id'], inter(d, j))[-1]['content']
for nm, p, res in (('P 安慰剂', PP, False), ('B1 挂示例', PB, False), ('H 结果预览', PH, True)):
    b = p.build(T[(d, j)]['db_id'], inter(d, j, res))[-1]['content']
    print(f'===== {nm}\n' + '\n'.join(difflib.unified_diff(a.split('\n'), b.split('\n'), lineterm='', n=0)))
