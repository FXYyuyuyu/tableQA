#!/usr/bin/env python3
"""e147-D:(a) 低票区(可观察)是否已包住 gold 难度带来的全部信息;(b) extra 题的结构缺口。"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths, dataset_dir; bootstrap_paths()
import ev as E
from eval.evaluation import Evaluator
from eval.process_sql import get_schema, Schema, get_sql
DD = dataset_dir('sparc'); EVA = Evaluator(); SCH = {}
def schema(db):
    if db not in SCH: SCH[db] = Schema(get_schema(os.path.join(DD, 'database', db, db + '.sqlite')))
    return SCH[db]
def hard(g, db):
    try: return EVA.eval_hardness(get_sql(schema(db), g))
    except Exception: return 'unk'
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, (None, None)
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, (((rows, len(cols)) if rows else ((), cols)), cols)
def build(split):
    if split == 'train':
        RUNS = {'e055首轮池': 'e147_e055fp', '两步规划': 'e147_plan2', '编辑式': 'e147_edit', 'e057首轮池': 'e147_e057fp',
                'e005': 'e147_e005', 'e007': 'e147_e007', '链式改写v2': 'e147_chainrw_v2', '编辑词表': 'e147_compedit'}
        TR = {n: {(str(json.loads(l)['dialog_id']), int(json.loads(l)['turn_id'])): json.loads(l)
                  for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8')} for n, r in RUNS.items()}
        NM = list(RUNS); keys = sorted(set.intersection(*[set(v) for v in TR.values()]))
        META = {k: dict(db=TR[NM[0]][k]['db_id'], gold=TR[NM[0]][k]['gold'], q=TR[NM[0]][k]['question'], turn=k[1]) for k in keys}
        SQL = {(n, k): (TR[n][k]['pred_sql'] or '').strip() for n in NM for k in keys}
    else:
        CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
        R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
        P = {'e055首轮池': 'e139_e055fp', '两步规划': 'e139_plan2', '编辑式': 'e139_edit', 'e057首轮池': 'e138a_full_hist',
             'e005': 'e139_e005', 'e007': 'e139_e007', '链式改写v2': 'e142_chainrw_bankv2', '编辑词表': 'e137_bi_compedit'}
        NM = list(P); keys = list(range(len(R)))
        META = {t: dict(db=R[t]['db_id'], gold=R[t]['gold'], q=R[t]['question'], turn=R[t]['turn_id']) for t in keys}
        SQL = {(n, t): (CH[P[n]]['sql'].get(str(t), '') or '') for n in NM for t in keys}
    jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in NM for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, jobs, chunksize=64))
    return NM, keys, META, SQL, EXE
def struct(sql):
    s = ' ' + re.sub(r'\s+', ' ', (sql or '').lower()) + ' '; t = []
    if ' except ' in s: t.append('EXCEPT')
    if ' intersect ' in s: t.append('INTERSECT')
    if ' union ' in s: t.append('UNION')
    if s.count(' select ') > 1: t.append('嵌套')
    if ' having ' in s: t.append('HAVING')
    if ' group by ' in s: t.append('GROUP BY')
    if s.count(' join ') >= 2: t.append('≥2 JOIN')
    return t or ['扁平单查询']
for split in ('train', 'dev'):
    NM, keys, META, SQL, EXE = build(split)
    sig = lambda n, k: EXE[(SQL[(n, k)], META[k]['db'])][0]
    col = lambda n, k: EXE[(SQL[(n, k)], META[k]['db'])][1]
    gs = {k: EXE[(META[k]['gold'], META[k]['db'])][0] for k in keys}
    ok = lambda n, k: sig(n, k) is not None and sig(n, k) == gs[k]
    def pick(k):
        g = defaultdict(list)
        for n in NM:
            if sig(n, k) is not None: g[sig(n, k)].append(n)
        if not g: return NM[0], 0, 1
        s = max(g, key=lambda s: (len(g[s]), -min(NM.index(n) for n in g[s]))); mem = g[s]
        if len(mem) >= 2:
            lv = [n for n in mem if col(n, k) is not None]
            if len(lv) >= 2:
                c = Counter(col(n, k) for n in lv).most_common(1)[0][0]; lv = [n for n in lv if col(n, k) == c]
            else: lv = mem
            return max(lv, key=lambda n: (float(E.SIGN @ E.form(SQL[(n, k)])), -NM.index(n))), len(mem), len(g)
        return mem[0], len(mem), len(g)
    PK = {k: pick(k) for k in keys}; hd = {k: hard(META[k]['gold'], META[k]['db']) for k in keys}
    N = len(keys); LOW = [k for k in keys if PK[k][1] <= 4]; HI = [k for k in keys if PK[k][1] >= 5]
    acc = lambda ks: 100 * sum(ok(PK[k][0], k) for k in ks) / max(len(ks), 1)
    orc = lambda ks: 100 * sum(any(ok(n, k) for n in NM) for k in ks) / max(len(ks), 1)
    print(f'\n=== {split} —— (a) 可观察低票区 vs gold 难度')
    print(f'  低票区(最大簇≤4票,推理时可见) {len(LOW)} 轮({100*len(LOW)/N:.1f}%) 数票对 {acc(LOW):.1f}% 池内有正解 {orc(LOW):.1f}% '
          f'⇒ 该区全收割可涨 {(orc(LOW)-acc(LOW))*len(LOW)/N/100*100:+.2f}pp')
    print(f'  高票区(≥5票)               {len(HI)} 轮({100*len(HI)/N:.1f}%) 数票对 {acc(HI):.1f}% 池内有正解 {orc(HI):.1f}% '
          f'⇒ 该区全收割可涨 {(orc(HI)-acc(HI))*len(HI)/N/100*100:+.2f}pp')
    print(f'  {"gold难度":<8}{"占比":>6}{"数票对":>8}{"| 低票区内数票对":>16}{"高票区内数票对":>16}')
    for h in ('easy', 'medium', 'hard', 'extra'):
        ks = [k for k in keys if hd[k] == h]; lo = [k for k in ks if PK[k][1] <= 4]; hi = [k for k in ks if PK[k][1] >= 5]
        print(f'  {h:<8}{100*len(ks)/N:>6.1f}%{acc(ks):>8.1f}%{acc(lo):>13.1f}%({len(lo):>3}){acc(hi):>13.1f}%({len(hi):>3})')
    if split == 'train':
        aw = [k for k in keys if not any(ok(n, k) for n in NM)]
        ex = [k for k in keys if hd[k] == 'extra']; exaw = [k for k in ex if k in set(aw)]
        print(f'\n=== (b) extra 题结构缺口(train,{len(ex)} 轮 extra,其中全错 {len(exaw)})')
        cg = Counter(t for k in ex for t in struct(META[k]['gold']))
        ca = Counter(t for k in exaw for t in struct(META[k]['gold']))
        print(f'  {"gold 结构":<12}{"extra 中占比":>12}{"该结构全错率":>14}')
        for t, c in cg.most_common():
            print(f'  {t:<12}{100*c/len(ex):>11.1f}%{100*ca[t]/c:>13.1f}%')
        best = max(NM, key=lambda n: sum(ok(n, k) for k in ex))
        print(f'  extra 上最强单链 = {best} {100*sum(ok(best,k) for k in ex)/len(ex):.1f}% | 数票 {acc(ex):.1f}% | pass@8 {orc(ex):.1f}%')
