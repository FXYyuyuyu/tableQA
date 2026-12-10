#!/usr/bin/env python3
"""e340(零 GPU):旧后处理 _normalize_and_truncate 改变语义的作用面。从 trace.response 还原模型原文,与 pred_sql 对照。用法:norm_census.py <sparc|cosql> <train|dev>"""
import json, re, sys, os
from collections import Counter
sys.path[:0] = ['src']
from mtsql.gen.parser import extract_sql_block
ds, sp = sys.argv[1], sys.argv[2]
R = {('sparc', 'train'): 'e216_e055fp_firstA e318t_plan1 e147_edit e170_shapefirst_vhfollow e147_e005 e318t_a7ng e147_chainrw_v2',
     ('cosql', 'train'): 'e326t_e055fp_lesson e326t_plan1 e326t_edit e326t_e170fix e326t_e005 e326t_a7ng e326t_chainrw',
     ('sparc', 'dev'): 'e316r_e215d_e055fp_lessonfirst e318d_plan1 e316r_e139_edit e316r_e224d_e170_fix e316r_e139_e005 e313d_p5 e316r_e142_chainrw_bankv2',
     ('cosql', 'dev'): 'e316c_e055fp_lesson e318c_plan1 e316c_edit e316c_e170fix e316c_e005 e318c_a7ng e316c_chainrw'}[(ds, sp)].split()
def raw_sql(resp):
    r = re.sub(r'(?is)<think>.*?</think>', '', resp or ''); r = re.sub(r'(?is)^.*</think>', '', r)
    return extract_sql_block(r)
def norm0(s):
    s = ' '.join(s.replace('==', '=').replace('<>', '!=').strip(';').split())
    return s.replace('INNER JOIN', 'JOIN').replace('inner join', 'join').replace('LEFT JOIN', 'JOIN').replace('left join', 'join')
print(f'#### {ds} {sp}')
T = Counter()
for k, r in enumerate(R):
    c = Counter()
    for l in open(f'src/runs/{r}/traces.jsonl'):
        x = json.loads(l); p = ' '.join((x.get('pred_sql') or '').split()); s = raw_sql(x.get('response')); c['轮'] += 1
        if not s: c['无原文'] += 1; continue
        if re.search(r'(?i)\bleft\s+(outer\s+)?join\b', s):
            c['LEFT'] += 1
            if re.search(r'(?i)\bis\s+null\b', s): c['LEFT+ISNULL'] += 1
        if re.search(r'(?i)\b\w+\.\*', s): c['T.*'] += 1
        n = norm0(s)
        if p and len(p.split()) < len(n.split()) and n.startswith(p[:max(1, len(p) - 1)]): c['截断'] += 1
        if not p: c['空'] += 1
    print(f'  P{k} {r}: {dict(c)}')
    T.update(c)
print('  合计', dict(T))
