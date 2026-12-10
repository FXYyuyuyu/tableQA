#!/usr/bin/env python3
"""e235 标注习惯一致性:首轮 vs 追问,train vs dev;gold 与模型(e055fp:train e216A / dev e215d)的同类行为率。
首轮习惯:H1 "which/what … X(复数)…" 列实体时 gold 用 SELECT *;H2 "each/for each/per" 计数时 gold 不输出分组列。
追问习惯(相对上一轮 gold / 本链上一轮):C1 缩小类(of those/which of them/among)本轮保留上一轮全部 WHERE;C2 同类本轮投影 = 上一轮投影;
C3 属性类(what are their / show their / what about their)投影被替换;C4 计数类(how many)外层投影只有计数;C5 "what about / how about X" 替换一个条件(WHERE 条件数不变且有变化)。"""
import json, os, re, sys
from collections import defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e221_follow_lesson']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
from diag import comps
import sqlglot
from sqlglot import exp

def star(sql):
    try: a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite'); s = a.find(exp.Select)
    except Exception: return None
    return s is not None and any(isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star)) for e in s.expressions)
def only_count(sql):
    try: a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite'); s = a.find(exp.Select)
    except Exception: return None
    return s is not None and len(s.expressions) == 1 and s.expressions[0].find(exp.Count) is not None
def habits(prev, cur, q):
    """返回 {习惯名: 是否成立 / None 不适用}。prev = 上一轮 SQL(首轮为 None)。"""
    ql = ' ' + q.lower() + ' '; out = {}
    C = comps(cur)
    if C is None: return out
    if prev is None:
        if re.search(r'^\s*(which|what|list|show)\b', ql) and not re.search(r'how many|number of|count|average|total|sum|maximum|minimum|name|id\b', ql):
            out['H1 首轮列实体用 SELECT *'] = bool(star(cur))
        if re.search(r'\b(each|for each|per|every)\b', ql) and re.search(r'how many|number of|count', ql) and C['GROUP']:
            out['H2 首轮逐组计数不输出分组列'] = bool(only_count(cur))
        return out
    P = comps(prev)
    if P is None: return out
    if re.search(r'\b(of those|of these|of them|which of|among|of the above)\b', ql):
        out['C1 缩小类保留上一轮全部 WHERE'] = P['WHERE'] <= C['WHERE']
        out['C2 缩小类投影不变'] = P['SEL'] == C['SEL']
    if re.search(r'\b(what (are|is) (their|its|the)|show (their|me their)|(what|how) about their|list their)\b', ql):
        out['C3 属性类投影被替换'] = P['SEL'] != C['SEL'] and not (P['SEL'] <= C['SEL'])
    if re.search(r'^\s*(how many|count|what is the number|what\'s the number)', ql):
        out['C4 计数类外层只有计数'] = bool(only_count(cur))
    if re.search(r'\b(what|how) about\b', ql) and P['WHERE']:
        out['C5 what about 替换一个条件'] = len(P['WHERE']) == len(C['WHERE']) and P['WHERE'] != C['WHERE']
    return out

def gold_rates(split):
    D = load_dialogues('sparc', split); R = defaultdict(lambda: [0, 0])
    for d in D:
        it = d['interaction']
        for j, t in enumerate(it):
            for h, v in habits(it[j - 1]['query'] if j else None, t['query'], t['utterance']).items():
                R[h][0] += 1; R[h][1] += v
    return R
def model_rates(run):
    T = {(t['dialog_id'], t['turn_id']): t for t in map(json.loads, open(f'src/runs/{run}/traces.jsonl'))}
    R = defaultdict(lambda: [0, 0])
    for (d, j), t in T.items():
        prev = T[(d, j - 1)]['pred_sql'] if j else None
        for h, v in habits(prev, t['pred_sql'], t['question']).items():
            R[h][0] += 1; R[h][1] += v
    return R
G = {s: gold_rates(s) for s in ('train', 'dev')}; M = {'train': model_rates('e216_e055fp_firstA'), 'dev': model_rates('e215d_e055fp_lessonfirst')}
print(f'{"习惯":<28}{"gold train":>16}{"gold dev":>16}{"模型 train":>16}{"模型 dev":>16}')
for h in sorted(set(G['train']) | set(G['dev'])):
    f = lambda R: f'{100*R[h][1]/R[h][0]:.0f}%(n={R[h][0]})' if R[h][0] else '-'
    print(f'{h:<28}{f(G["train"]):>16}{f(G["dev"]):>16}{f(M["train"]):>16}{f(M["dev"]):>16}')
