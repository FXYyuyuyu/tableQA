#!/usr/bin/env python3
"""e272 (c) 零 GPU 代理(train 镜像 1233 轮,同库排除):检索型 5 链(e055fp / plan2 / e170 / chainrw / 编辑词表)每轮实际取到的前 k 个示例。
(1) 链间示例重叠(两两 Jaccard 均值);(2) 按库不相交分组(n 组,链 i 用第 i mod n 组)后:重叠、示例 gold 角色向量 = 目标 gold 的比例、问句词重叠。
分组实现 = 原排序取前 400 再按组过滤取前 k(与"只在该组里检索"等价)。"""
import json, os, sys, hashlib, itertools, re
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import mtsql.planning.transition as TR
from mtsql.state.rolestate import vector as rv
from mtsql.data.loader import load_dialogues
idx = TR.TransitionIndex('sparc')
# 链名, 首轮按轮型检索?, 向量?, k
CH = [('e055fp', True, False, 6), ('plan2', False, False, 6), ('e170', True, True, 6), ('chainrw', False, False, 4), ('compedit', False, False, 6)]
IDS = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json'))
D = load_dialogues('sparc', 'train'); D = [D[i] for i in IDS]
part = lambda db, n: int(hashlib.md5(db.encode()).hexdigest(), 16) % n
ALL = load_dialogues('sparc', 'train'); DBMAP = {}
for d in ALL:
    it = d['interaction']
    for j in range(len(it)):
        DBMAP[(it[j - 1]['utterance'] if j else '', it[j]['utterance'], it[j]['query'])] = d['database_id']
        DBMAP.setdefault(('', it[j]['utterance'], it[j]['query']), d['database_id'])


def demos(d, j, turnaware, embed, k, n=0, g=0):
    it = d['interaction']; TR._TLS.exclude_db = d['database_id']
    K = 400 if n else k
    if j == 0 and turnaware: ex = idx.retrieve_first(it[0]['utterance'], K, embed=embed); dbof = 1
    else: ex = idx.retrieve(it[j]['utterance'], K, embed=embed, prev_q=it[j - 1]['utterance'] if j else ''); dbof = 0
    if n: ex = [e for e in ex if part(DBMAP.get((e.get('prev_q', ''), e['cur_q'], e['cur_sql']), ''), n) == g][:k]
    return ex


key = lambda e: (e.get('prev_q', ''), e['cur_q'], e['cur_sql'])
sample = [(d, j) for d in D for j in range(len(d['interaction']))]

for n in (0, 2, 5):
    res = {}
    for ci, (nm, ta, em, k) in enumerate(CH):
        res[nm] = [demos(d, j, ta, em, k, n, ci % n if n else 0) for d, j in sample]
    ov = []
    for a, b in itertools.combinations([c[0] for c in CH], 2):
        ov.append(sum(len(set(map(key, x)) & set(map(key, y))) / max(len(set(map(key, x)) | set(map(key, y))), 1) for x, y in zip(res[a], res[b])) / len(sample))
    line = f'分组 n={n or "无"}:链间示例重叠 {100*sum(ov)/len(ov):.1f}% |'
    for nm, *_ in CH:
        rm = sum(sum(rv(e['cur_sql']) == rv(d['interaction'][j]['query']) for e in ex) / max(len(ex), 1) for ex, (d, j) in zip(res[nm], sample)) / len(sample)
        line += f' {nm} 角色同 gold {100*rm:.1f}%'
    miss = sum(DBMAP.get((e.get('prev_q', ''), e['cur_q'], e['cur_sql'])) is None for nm in res for ex in res[nm][:200] for e in ex)
    print(line, f'| 示例找不到来源库 {miss}', flush=True)
