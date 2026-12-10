#!/usr/bin/env python3
"""e183(用户第 4 点):A7 首轮还错在哪。train 镜像设计 + dev 描述(dev 另交叉 e163 审读标签)。
1 首轮错轮中:池内(现役 8 链)有链答对的比例;检索链(e055 / e057)答对、A7 错 vs A7 对、检索链都错 的对比。
2 错误分量(对 gold,结构差):投影 / 条件 / 聚合分组 / 排序条数 / 用表 / 集合嵌套 / 同结构。"""
import json, os, re, sys
import numpy as np
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror', 'src/experiments/e167_band_anatomy', 'src/experiments/e163_first_error']
import anatomy as A
import flip_band as F
from band import diff

for split in ('train', 'dev'):
    if split == 'train':
        F.VARIANTS = {'A7': ('e179_opfirst_a7', 'e055首轮池', None)}
        keys, OK, SIG, FORM = F.load_train()
        _, META, SQL, _ = A.load('train')
        S = {}
        for l in open('src/runs/e179_opfirst_a7/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); S[(str(t['dialog_id']), int(t['turn_id']))] = t['pred_sql'] or ''
    else:
        F.VARIANTS = {'A7': ('x', 'e055首轮池', 'e179d_opfirst_a7')}
        keys, OK, SIG, FORM, _ = F.load_dev()
        _, META, SQL, _ = A.load('dev')
        CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
        R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
        t_of = {(str(r['dialog_id']), r['turn_id']): t for t, r in enumerate(R)}
        S = {k: CH['e179d_opfirst_a7']['sql'].get(str(t_of[k]), '') or '' for k in keys}
    fk = [k for k in keys if k[1] == 0]
    wrong = [k for k in fk if not OK[('A7', k)]]
    c = Counter(); comp = Counter()
    for k in fk:
        a7, e55, e57 = OK[('A7', k)], OK[('e055首轮池', k)], OK[('e057首轮池', k)]
        c[('A7对', '检索链对' if (e55 or e57) else '检索链都错')] += a7
        c[('A7错', '检索链对' if (e55 or e57) else '检索链都错')] += not a7
    for k in wrong:
        pool = any(OK[(n, k)] for n in A.NM)
        c['错·池有正解'] += pool
        for x in diff(S[k], META[k]['gold']): comp[x] += 1
    print(f'\n## {split}:首轮 {len(fk)},A7 对 {100*np.mean([OK[("A7",k)] for k in fk]):.2f};e055 {100*np.mean([OK[("e055首轮池",k)] for k in fk]):.2f};e057 {100*np.mean([OK[("e057首轮池",k)] for k in fk]):.2f}')
    print(f'  A7 错 {len(wrong)} 轮:池内有链答对 {c["错·池有正解"]};其中 e055/e057 至少一条对 {c[("A7错","检索链对")]};'
          f'反向(A7 对而 e055/e057 都错){c[("A7对","检索链都错")]}')
    print('  A7 首轮错的结构差(对 gold,多标签):' + ' / '.join(f'{a} {b}' for a, b in comp.most_common()))
