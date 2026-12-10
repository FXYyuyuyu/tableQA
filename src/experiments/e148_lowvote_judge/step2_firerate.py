#!/usr/bin/env python3
"""e148-2:现役确定性 8 路池上,按票占比分层的开火率 / 胜方正确率 p / 前二团可达上限。
判官是"胜方 vs 第二大团"的二选一 ⇒ 正解必须落在前二团才可能被救到。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths, dataset_dir; bootstrap_paths()
import ev as E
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
        META = {k: dict(db=TR[NM[0]][k]['db_id'], gold=TR[NM[0]][k]['gold']) for k in keys}
        SQL = {(n, k): (TR[n][k]['pred_sql'] or '').strip() for n in NM for k in keys}
    else:
        CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
        R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
        P = {'e055首轮池': 'e139_e055fp', '两步规划': 'e139_plan2', '编辑式': 'e139_edit', 'e057首轮池': 'e138a_full_hist',
             'e005': 'e139_e005', 'e007': 'e139_e007', '链式改写v2': 'e142_chainrw_bankv2', '编辑词表': 'e137_bi_compedit'}
        NM = list(P); keys = list(range(len(R)))
        META = {t: dict(db=R[t]['db_id'], gold=R[t]['gold']) for t in keys}
        SQL = {(n, t): (CH[P[n]]['sql'].get(str(t), '') or '') for n in NM for t in keys}
    jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in NM for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, jobs, chunksize=64))
    return NM, keys, META, SQL, EXE
for split in ('train', 'dev'):
    NM, keys, META, SQL, EXE = build(split)
    sig = lambda n, k: EXE[(SQL[(n, k)], META[k]['db'])][0]
    col = lambda n, k: EXE[(SQL[(n, k)], META[k]['db'])][1]
    gs = {k: EXE[(META[k]['gold'], META[k]['db'])][0] for k in keys}
    ok = lambda n, k: sig(n, k) is not None and sig(n, k) == gs[k]
    def rep(k, mem):
        if len(mem) >= 2:
            lv = [n for n in mem if col(n, k) is not None]
            if len(lv) >= 2:
                c = Counter(col(n, k) for n in lv).most_common(1)[0][0]; lv = [n for n in lv if col(n, k) == c]
            else: lv = mem
            return max(lv, key=lambda n: (float(E.SIGN @ E.form(SQL[(n, k)])), -NM.index(n)))
        return mem[0]
    ST = {}
    for k in keys:
        g = defaultdict(list)
        for n in NM:
            if sig(n, k) is not None: g[sig(n, k)].append(n)
        if not g: ST[k] = (NM[0], None, 0, 0, 1); continue
        order = sorted(g, key=lambda s: (-len(g[s]), min(NM.index(n) for n in g[s])))
        w = rep(k, g[order[0]]); r = rep(k, g[order[1]]) if len(order) > 1 else None
        ST[k] = (w, r, len(g[order[0]]), sum(len(v) for v in g.values()), len(g))
    N = len(keys)
    print(f'\n===== {split}(8 路确定性池,{N} 轮)=====')
    print(f'  {"票占比":<11}{"轮数":>5}{"占比":>7}{"数票对p":>9}{"第二团对":>9}{"正解在前二团":>12}{"池内有正解":>10}{"该层全收割":>10}')
    BK = [('≤0.45', lambda s: s <= .45), ('0.46–0.65', lambda s: .45 < s <= .65), ('>0.65', lambda s: s > .65)]
    for name, f in BK:
        ks = [k for k in keys if ST[k][3] and f(ST[k][2] / ST[k][3])]
        if not ks: continue
        p = sum(ok(ST[k][0], k) for k in ks) / len(ks)
        r2 = sum(ST[k][1] is not None and ok(ST[k][1], k) for k in ks) / len(ks)
        top2 = sum(ok(ST[k][0], k) or (ST[k][1] is not None and ok(ST[k][1], k)) for k in ks) / len(ks)
        orc = sum(any(ok(n, k) for n in NM) for k in ks) / len(ks)
        print(f'  {name:<11}{len(ks):>5}{100*len(ks)/N:>6.1f}%{100*p:>8.1f}%{100*r2:>8.1f}%{100*top2:>11.1f}%'
              f'{100*orc:>9.1f}%{100*(top2-p)*len(ks)/N:>+9.2f}pp')
    for name, f in BK:
        ks = [k for k in keys if ST[k][3] and f(ST[k][2] / ST[k][3])]
        if not ks or name != '≤0.45': continue
        p = sum(ok(ST[k][0], k) for k in ks) / len(ks)
        top2 = sum(ok(ST[k][0], k) or (ST[k][1] is not None and ok(ST[k][1], k)) for k in ks) / len(ks)
        for a in (0.55, 0.65, 0.70, 0.765):
            gain = (a * top2 - p) * len(ks) / N * 100
            print(f'    若判官在该层判准 a={a:.2f}(前二团内):期望 {gain:+.2f}pp')
