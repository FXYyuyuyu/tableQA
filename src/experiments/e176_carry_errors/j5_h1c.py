#!/usr/bin/env python3
"""e176-B J5:H1b 的缺口——问句含 number/count 但它们是排序依据而非要返回的列。
适用:顶层 SELECT 同时有非聚合列与聚合项,该聚合项出现在 ORDER BY(即 H1 结构),且问句含计数词(H1b 不开火的那部分)。
分线索看 gold 的做法(保留聚合列 / 去掉),SParC train 非镜像对话 gold 统计;再看 train 镜像部署式答案上"去掉"的改对 / 改坏。"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error', 'src/experiments/e158_calibration_hints']
import anatomy as A
from blocs import load
from h1_rule import rewrite as h1b, ASK
from transform_probe import canon, run
from mtsql.data.loader import load_dialogues
import sqlglot
from sqlglot import exp
CUE = {'问实体(who/which/name/id)': re.compile(r'\b(who|which|names?|ids?)\b', re.I),
       '纯排序(order/sort/descending)': re.compile(r'\b(order|sort|sorted|ascending|descending|decreasing|increasing)\b', re.I),
       '最高级(most/least/greatest...)': re.compile(r'\b(most|least|greatest|largest|smallest|highest|lowest|fewest|top)\b', re.I),
       '显式并列要数(and the number / with (the|their) count)': re.compile(r'\b(and|with|along with|as well as|also)\b.{0,20}\b(number|count|counts|how many)\b', re.I)}


def h1struct(sql):
    """返回 (是否 H1 结构, 聚合项是否在 SELECT)。H1 结构 = 顶层 ORDER BY 含聚合,且 SELECT 有非聚合列。"""
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    s = t if isinstance(t, exp.Select) else None
    if s is None or not s.args.get('order'): return None
    oaggs = {a.sql().lower() for o in s.args['order'].expressions for a in o.find_all(exp.AggFunc)}
    if not oaggs: return None
    nonagg = [e for e in s.expressions if not e.find(exp.AggFunc)]
    if not nonagg: return None
    return any((e.this if isinstance(e, exp.Alias) else e).sql().lower() in oaggs for e in s.expressions)


def main():
    D = load_dialogues('sparc', 'train')
    ms = set(json.load(open('src/experiments/e147_train_mirror/mirror_ids.json')))
    c = defaultdict(Counter)
    for i, d in enumerate(D):
        if i in ms: continue
        for j, t in enumerate(d['interaction']):
            v = h1struct(t['query'])
            if v is None: continue
            q = t['utterance']; ask = bool(ASK.search(q))
            tags = ['全部'] + (['含计数词(H1b 不开火)'] if ask else ['无计数词(H1b 开火)'])
            if ask:
                tags += [f'含计数词·{n}' for n, r in CUE.items() if r.search(q)]
            for g in tags: c[g]['n'] += 1; c[g]['保留'] += v
    print('## SParC train 非镜像 gold:H1 结构中"排序用的聚合是否也放进 SELECT"')
    for g, x in c.items(): print(f'  {g:<40} n={x["n"]:>4}  保留 {100*x["保留"]/x["n"]:.0f}%')
    # train 镜像部署式答案
    keys, META, SQL, _ = A.load('train'); _, OK, SIG, FORM = load('train')
    mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json'))
    Q = {k: D[mids[int(k[0])]]['interaction'][k[1]]['utterance'] for k in keys}
    FIN = {}
    for k in keys:
        g = defaultdict(list)
        for n in A.NM:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        if not g: FIN[k] = SQL[(A.NM[0], k)]; continue
        best = max(g, key=lambda s: (len(g[s]), -min(A.NM.index(n) for n in g[s])))
        r = max(g[best], key=lambda n: (FORM[(n, k)], -A.NM.index(n)))
        FIN[k] = h1b(SQL[(r, k)], Q[k], True) or SQL[(r, k)]
    cand = {k: h1b(FIN[k], Q[k], False) for k in keys if ASK.search(Q[k]) and h1struct(FIN[k])}
    cand = {k: v for k, v in cand.items() if v and v != FIN[k]}
    jobs = sorted({(s, META[k]['db']) for k in cand for s in (FIN[k], cand[k], META[k]['gold'])})
    with ProcessPoolExecutor(max_workers=16) as ex: RAW = dict(ex.map(run, jobs, chunksize=4))
    def ok(s, k):
        g = RAW[(META[k]['gold'], META[k]['db'])]; r = RAW.get((s, META[k]['db']))
        if r is None or g is None or canon(r) != canon(g): return False
        return canon(r, True) == canon(g, True) if 'order by' in META[k]['gold'].lower() else True
    res = defaultdict(Counter)
    for k, v in cand.items():
        a, b = ok(FIN[k], k), ok(v, k)
        for g in ['全部'] + [n for n, r in CUE.items() if r.search(Q[k])] + (['首轮'] if k[1] == 0 else ['追问']):
            res[g]['n'] += 1; res[g]['改对'] += b and not a; res[g]['改坏'] += a and not b
    print('\n## train 镜像部署式答案:含计数词的 H1 结构轮,去掉排序用聚合')
    for g, x in res.items(): print(f'  {g:<40} 适用 {x["n"]:>3}  改对 {x["改对"]} / 改坏 {x["改坏"]}')


if __name__ == '__main__':
    main()
