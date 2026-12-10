#!/usr/bin/env python3
"""e319 CoSQL 版(由 e176 build_catalog_v2.py 生成)。e176-v2:按用户第 2 点重建成分目录(A2 用)。镜像外 train gold。
首轮部分:成分用法 + 首轮问句中的触发短语(1–3 词);示例候选(首轮、SQL<200 字符),运行时按"覆盖尽量多未覆盖成分"贪心挑选、互不重复、排除当前库。
追问部分:追问轮"本轮新引入"的成分(本轮 gold 成分 − 上一轮 gold 成分),从这些追问问句中挖与该成分高频共现的短语(提升度 ≥2、≥8 个库)。"""
import json, os, re, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e176_op_first']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
from j5 import comps
from build_catalog import USAGE, EN, STOP
TOK = re.compile(r"[a-z]+(?:'[a-z]+)?")


def grams(q):
    w = TOK.findall(q.lower()); out = set()
    for n in (1, 2, 3):
        for i in range(len(w) - n + 1):
            g = w[i:i + n]
            if g[0] in STOP or g[-1] in STOP: continue
            out.add(' '.join(g))
    return out


def mine(rows, min_c, min_db, lift_min=2.0, top=7):
    """rows: [(问句短语集合, 该轮成分集合, 库)]"""
    n = len(rows); fc = Counter(); gc = Counter(); gcc = Counter(); gdb = defaultdict(set)
    for gs, cs, db in rows:
        for c in cs: fc[c] += 1
        for g in gs:
            gc[g] += 1
            for c in cs: gcc[(g, c)] += 1; gdb[(g, c)].add(db)
    out = {}
    for c, f in fc.items():
        if c not in USAGE: continue
        base = f / n
        cand = [((gcc[(g, c)] / gc[g]) / base, g) for g in gc if gc[g] >= min_c and gcc[(g, c)] >= 6 and len(gdb[(g, c)]) >= min_db]
        cand = [g for l, g in sorted(cand, reverse=True) if l >= lift_min]
        keep = []
        for g in cand:                               # 去掉被已选短语包含的冗余项
            if any(g in k or k in g for k in keep): continue
            keep.append(g)
            if len(keep) == top: break
        out[c] = dict(freq=f, share=round(100 * base, 1), cues=keep)
    return out


def main():
    D = load_dialogues('cosql', 'train')
    mirror = set()   # e319:CoSQL 无镜像评测集,用全部 train
    first, follow, cands = [], [], []
    for i, d in enumerate(D):
        if i in mirror: continue
        it = d['interaction']; prev = None
        for j, t in enumerate(it):
            c = comps(t['query'])
            if c is None: prev = None; continue
            if j == 0:
                first.append((grams(t['utterance']), c, d['database_id']))
                if len(t['query']) < 200:
                    cands.append(dict(db=d['database_id'], q=t['utterance'], sql=' '.join(t['query'].split()),
                                      comps=sorted(x for x in c if x in USAGE)))
            elif prev is not None:
                new = c - prev
                follow.append((grams(t['utterance']), new, d['database_id']))
            prev = c
    F = mine(first, 15, 6); U = mine(follow, 20, 8)
    order = [x for x, _ in sorted(F.items(), key=lambda kv: -kv[1]['freq'])]
    cat = dict(first=[dict(key=x, comp=EN.get(x, x), usage=USAGE[x], share=F[x]['share'], cues=F[x]['cues']) for x in order],
               followup=[dict(key=x, comp=EN.get(x, x), share=U[x]['share'], cues=U[x]['cues'])
                         for x, _ in sorted(U.items(), key=lambda kv: -kv[1]['freq']) if U[x]['cues']],
               examples=sorted(cands, key=lambda e: (-len(e['comps']), len(e['sql'])))[:400])
    json.dump(cat, open('src/experiments/e319_cosql_resources/catalog_v2_cosql.json', 'w'), ensure_ascii=False, indent=1)
    print(f'首轮 {len(first)} / 追问 {len(follow)} / 示例候选 {len(cands)}(存 400)')
    print('## 首轮触发短语'); [print(f"  {c['comp']:<24} {c['share']:>5}%  {c['cues']}") for c in cat['first']]
    print('## 追问新引入成分的触发短语'); [print(f"  {c['comp']:<24} {c['share']:>5}%  {c['cues']}") for c in cat['followup']]


if __name__ == '__main__':
    main()
