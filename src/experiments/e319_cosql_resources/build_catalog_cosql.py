#!/usr/bin/env python3
"""e319 CoSQL 版(由 e176 build_catalog.py 生成,只换数据集与输出)。e176:从 train gold 挖 SQL 成分目录(用户第 1 点"先定操作"的原材料)。
对每个成分:出现频率;问句触发词(首轮看全部成分,追问只看本轮新引入的成分;词对成分的提升度,词频 ≥30);
3 个示例(镜像集以外的首轮对话、互不同库、SQL 短),运行时排除与当前库相同的示例。输出 catalog.json。"""
import json, os, re, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e176_op_first']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
from j5 import comps
TOK = re.compile(r"[a-z]+(?:'[a-z]+)?")
STOP = set('the a an of for and or in on to is are was were be what which who whom show list give me all each with by that this their its it they them those these do does did from as at please also can you i we'.split())
USAGE = {
    'JOIN': 'combine two tables through a foreign key when the question mentions attributes of both',
    'WHERE': 'keep only rows that satisfy a condition stated in the question (a value, a comparison, a pattern)',
    'GROUP BY': 'one output row per group ("for each / per / every X") together with an aggregate',
    'HAVING': 'a condition on a group aggregate ("with at least / more than N ...")',
    'ORDER BY': 'sort the result ("sorted / ordered / in descending order", or a superlative with LIMIT)',
    'LIMIT': 'keep only the first rows after sorting (a superlative: "the most / least / highest / top N")',
    'COUNT': 'count rows ("how many", "number of")', 'COUNT DISTINCT': 'count different values ("how many different ...")',
    'AVG': 'average value', 'SUM': 'total value', 'MAX': 'largest value', 'MIN': 'smallest value',
    '嵌套子查询': 'use the result of an inner query as a set or a value (IN (SELECT ...))',
    '与子查询比较': 'compare with a value computed by an inner query ("above the average", "older than the oldest ...")',
    'NOT IN/EXISTS': 'exclude entities that appear in another relation ("do not have / never / without")',
    'EXCEPT': 'rows of the first query that are not in the second ("but not", "except")',
    'INTERSECT': 'rows that satisfy both queries ("both A and B")', 'UNION': 'rows of either query ("A or B" over different conditions)',
}
EN = {'嵌套子查询': 'NESTED IN (SELECT ...)', '与子查询比较': 'COMPARE WITH SUBQUERY', 'NOT IN/EXISTS': 'NOT IN (SELECT ...)'}


def main():
    D = load_dialogues('cosql', 'train')
    mirror = set()   # e319:CoSQL 无镜像评测集,用全部 train
    freq = Counter(); wc = Counter(); wcc = Counter(); wdb = defaultdict(set); n = 0; ex = defaultdict(list)
    for i, d in enumerate(D):
        it = d['interaction']; prev = frozenset()
        for j, t in enumerate(it):
            c = comps(t['query'])
            if c is None: prev = frozenset(); continue
            new = c if j == 0 else c - prev
            prev = c
            if i in mirror: continue
            n += 1
            for x in new: freq[x] += 1
            ws = {w for w in TOK.findall(t['utterance'].lower()) if w not in STOP}
            for w in ws:
                wc[w] += 1
                for x in new: wcc[(w, x)] += 1; wdb[(w, x)].add(d['database_id'])
            if j == 0 and len(t['query']) < 200:
                for x in c: ex[x].append((len(t['query']), d['database_id'], t['utterance'], t['query']))
    cat = []
    for x, f in freq.most_common():
        if x not in USAGE or f < 15: continue
        base = f / n
        cues = sorted(((wcc[(w, x)] / wc[w]) / base, w) for w in wc if wc[w] >= 30 and wcc[(w, x)] >= 8 and len(wdb[(w, x)]) >= 8)
        cues = [w for lift, w in sorted(cues, reverse=True)[:6] if lift >= 1.8]
        picks, dbs = [], set()
        hit = lambda q: any(w in TOK.findall(q.lower()) for w in cues)
        for L, db, q, s in sorted(ex[x], key=lambda e: (not hit(e[2]), e[0])):
            if db in dbs: continue
            picks.append(dict(db=db, q=q, sql=' '.join(s.split()))); dbs.add(db)
            if len(picks) == 3: break
        cat.append(dict(comp=EN.get(x, x), key=x, freq=f, share=round(100 * base, 1), usage=USAGE[x], cues=cues, examples=picks))
    json.dump(cat, open('src/experiments/e319_cosql_resources/catalog_cosql.json', 'w'), ensure_ascii=False, indent=1)
    print(f'统计轮数 {n}(镜像外)')
    for c in cat:
        print(f"  {c['comp']:<24} 新引入 {c['freq']:>5}({c['share']}%)  触发词 {c['cues']}  示例 {(c['examples'] or [{'q':'-','sql':'-'}])[0]['q'][:45]} || {(c['examples'] or [{'q':'-','sql':'-'}])[0]['sql'][:60]}")


if __name__ == '__main__':
    main()
