#!/usr/bin/env python3
"""e251 六行程式 PROJECTION 四条习惯规则与 train gold 的一致率(J5,零 GPU)。
规则(系统提示原文):
 R1 整实体问句("what/who are (all) the X"、"show/list the X"、"... ordered by ...")→ SELECT *;
 R2 这类查询的 REFINE 追问保留上一轮 SELECT *;
 R3 点名属性 → 只要这些列,不加 id/name/count;
 R4 "how many ..." → 单个 COUNT 列。
1 全 train gold:每条规则适用轮数、gold 遵守率(首轮 / 追问分开)。
2 train 镜像集 e055fp 链:投影错误轮中,预测遵守规则而 gold 不遵守(规则与 gold 冲突) vs 预测违反规则而 gold 遵守(模型没执行规则)。
用法:rule_j5.py"""
import json, os, re, sys
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e249_how_oracle', 'src/experiments/e248_ops_check']
sys.argv = sys.argv[:1] + ['train']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
import proj_j5 as PJ, opdiff as O

ENT = re.compile(r"^\s*(what|who|which)\s+(are|is|were|was)\s+(all\s+)?(the\s+)?[\w\s]+?\??\s*$|^\s*(show|list|give|find|display|return|get|tell)\s+(me\s+|us\s+)?(all\s+)?(the\s+|of the\s+)?[\w\s]+?[.?!]?\s*$", re.I)
ATTR = re.compile(r"\b(name|names|id|ids|age|ages|title|titles|address|city|country|date|year|price|salary|number of|code|type|email|phone|description|location|capacity|height|weight|rank|score|population|gender|sex|budget)\b", re.I)
HOWMANY = re.compile(r'^\s*how many\b', re.I)


def apply(q, prev_p, prev_q):
    """返回适用的规则集合(按问句;R2 需上一轮投影为 *)。"""
    r = set()
    if HOWMANY.search(q): r.add('R4')
    elif ENT.search(q) and not ATTR.search(q): r.add('R1')
    elif ATTR.search(q): r.add('R3')
    if prev_p is not None and '*' in prev_p and not HOWMANY.search(q) and not ATTR.search(q): r.add('R2')
    return r


def obey(rule, p, prev_p):
    if p is None: return None
    aggs = {x for x in p if '(' in x}
    if rule in ('R1', 'R2'): return '*' in p
    if rule == 'R4': return len(p) == 1 and all(x.startswith('count(') for x in p)
    if rule == 'R3': return '*' not in p and not (len(p) > 1 and any(x.startswith('count(') for x in aggs))
    return None


def main():
    C = Counter()
    for d in load_dialogues('sparc', 'train'):
        it = d['interaction']
        for j, t in enumerate(it):
            p = PJ.proj(t['query']); pp = PJ.proj(it[j - 1]['query']) if j else None
            pos = '首轮' if j == 0 else '追问'
            for r in apply(t['utterance'], pp, it[j - 1]['utterance'] if j else ''):
                o = obey(r, p, pp)
                if o is None: continue
                C[r, pos, 'n'] += 1; C[r, pos, 'ok'] += o
    print('== 全 train gold:规则适用轮数 / gold 遵守率')
    for r in ('R1', 'R2', 'R3', 'R4'):
        print('  ' + r + '  ' + '  '.join(f'{pos} {C[r, pos, "n"]} 轮 遵守 {100*C[r, pos, "ok"]/max(C[r, pos, "n"],1):.1f}%' for pos in ('首轮', '追问')))
    A = {(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open('src/runs/e216_e055fp_firstA/traces.jsonl'))}
    E = Counter()
    for k, t in A.items():
        g = PJ.proj(t['gold']); p = PJ.proj(t['pred_sql'])
        if g is None or p is None or g == p: continue
        pk = (k[0], k[1] - 1)
        pp = PJ.proj(A[pk]['pred_sql']) if k[1] else None
        for r in apply(t['question'], pp, A[pk]['question'] if k[1] else ''):
            og, op = obey(r, g, pp), obey(r, p, pp)
            E[r, '错'] += 1
            if op and not og: E[r, '模型守规则·gold 不守'] += 1
            if og and not op: E[r, '模型违规·gold 守'] += 1
    print('== train 镜像 e055fp:投影错误轮(首轮 + 追问)')
    for r in ('R1', 'R2', 'R3', 'R4'):
        print(f'  {r}  投影错 {E[r, "错"]}:模型守规则而 gold 不守 {E[r, "模型守规则·gold 不守"]} / 模型违规而 gold 守 {E[r, "模型违规·gold 守"]}')


if __name__ == '__main__':
    main()
