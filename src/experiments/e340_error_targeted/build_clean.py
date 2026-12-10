#!/usr/bin/env python3
"""e340 第 2 点:经验库与示例库清洗。
 D1 外键矛盾 / 自等连接(e330 gold_fk,taut / contra)直接剔除；
 D2 四个同源视图都未复现 gold 只标记待审，不作 gold 错判据；
 D3 错 SQL 是旧后处理的产物(截断尾、去 LEFT 后的 IS NULL)，从经验库剔除。
输出:bank_clean.jsonl(经验库)、drop_clean_<ds>.json(示例库,transition._dk 键,配 demo_drop)。用法:build_clean.py"""
import json, os, re, sys
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO); sys.path[:0] = [REPO, 'src']
from mtsql.planning.transition import _dk
E = 'src/experiments/e340_error_targeted'; C3 = 'src/experiments/e330_clean_resources'
ART = re.compile(r'(?i)(\b(WHERE|ON|AND|OR|HAVING)\s+[\w\.]+\s*$)')


def artifact(w):
    if not w: return False
    if ART.search(w): return True
    return bool(re.search(r'(?i)\bis\s+null\b', w) and re.search(r'(?i)\bjoin\b', w) and not re.search(r'(?i)\bleft\s+join\b', w))


for ds in ('sparc', 'cosql'):
    FK = {k for k, v in json.load(open(f'{C3}/gold_fk_{ds}.json')).items() if set(v) & {'taut', 'contra'}}
    CR = json.load(open(f'{E}/corrob_{ds}.json')); NO = {k for k, v in CR.items() if v['n_ex'] == 0 and v.get('n_unknown', 0) == 0}
    # D2 在 CoSQL/SParC 分别覆盖了约一半可疑轮，其中包含合法难例。
    # 留作人工审计清单，避免把模型共同失败误当成 gold 错。
    json.dump(sorted(NO), open(f'{E}/suspect_no_repro_{ds}.json', 'w'), ensure_ascii=False)
    drop = FK
    json.dump(sorted(drop), open(f'{E}/drop_clean_{ds}.json', 'w'), ensure_ascii=False)
    old = set(json.load(open(f'{C3}/drop_selfver_{ds}.json')))
    print(f'{ds} 示例库:外键 / 自等剔除 {len(FK)},无复现待审 {len(NO)},合计剔除 {len(drop)};e330 单链自验证剔除 {len(old)},本次保留其中 {len(old - drop)} 条难例', flush=True)
    if ds == 'sparc':
        c = Counter(); O = open(f'{E}/bank_clean.jsonl', 'w', encoding='utf-8')
        for l in open('src/experiments/e212_full_bank/bank_full.jsonl', encoding='utf-8'):
            x = json.loads(l); k = _dk(x['q'], x['gold']); c['全部'] += 1; has = bool(x.get('lesson'))
            if not has: c['无教训'] += 1
            if k in FK: c['D1 外键'] += has; continue
            if k in NO: c['D2 无复现待审(保留)'] += has
            if artifact(x.get('wrong')): c['D3 后处理产物'] += has; continue
            c['保留(有教训)'] += has; O.write(json.dumps(x, ensure_ascii=False) + '\n')
        print('  经验库', dict(c), flush=True)
