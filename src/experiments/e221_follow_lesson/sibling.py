#!/usr/bin/env python3
"""e221 步骤 0e:train 评估只排除同库,未排除同领域兄弟库(库名去掉末尾 _数字 后相同,如 college_1/college_3)。
检验:train 上追问注入的改对 / 改错是否集中在 top-3 教训含兄弟库的轮;dev 库与 train 库是否有兄弟关系。"""
import json, os, re, sys
from collections import defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e221_follow_lesson']
from diag import label_bank, turns, labels, retrieve
fam = lambda db: re.sub(r'_\d+$', '', db)
B = label_bank('src/experiments/e216_first_bank/bank_follow.jsonl')
bank_fams = {fam(x['db']) for x in B}
for split in ('train', 'dev'):
    la, lb = labels(split); S = defaultdict(lambda: [0, 0, 0]); dbs = set()
    for row in turns(split):
        k, db, pq, q = row[:4]; dbs.add(db)
        if k[1] == 0: continue
        a, b = la(k), lb(k)
        if a is None or b is None: continue
        top = retrieve(B, db, pq, q)
        ns = sum(fam(x['db']) == fam(db) for x in top)
        s = S[f'兄弟库教训 {min(ns, 1)}+' if ns else '无兄弟库教训']; s[0] += 1; s[1] += (b and not a); s[2] += (a and not b)
    print(f'## {split}:{len(dbs)} 个库,有兄弟库在经验库中的 {sum(fam(d) in bank_fams for d in dbs)}')
    for t, (n, w, l) in sorted(S.items()): print(f'   {t:<12} 轮 {n:>4}  改对 {w:>3} / 改错 {l:>3}  净 {w - l:+d}')
