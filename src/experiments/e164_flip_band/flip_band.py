#!/usr/bin/env python3
"""e164:以"可翻盘带净翻盘数"评估已有候选变体(train 镜像设计;dev 只作对照)。零 GPU。

可翻盘带 B = 基准池(现役 8 条)在该轮有 ≥2 个执行簇、且第一与第二大簇票差 ≤1 的轮。
对每个变体 v:
  替换同宿主槽(形状版替换原链 …)或作第 9 条加入后,重新数票(最大簇 → 写法先验 → 位置);
  报 B 内翻对 / 翻错 / 净,B 外翻对 / 翻错,以及 B 内"v 答对而原链答错"的比例。
目标:找出在 B 内有正净翻盘、且 B 外不伤的变体,作为候选增强方向。
"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = ['src/experiments/e149_oracle_anatomy', 'src/experiments/e147_train_mirror']
import anatomy as A
from transform_probe import canon, run
from repair_mirror import rep

# 变体:(train 运行名, 替换的宿主链名 或 None=作第 9 条, dev 通道名)
VARIANTS = {
    'e057+形状': ('e160_shape', 'e057首轮池', 'e160d_shape'),
    'e057+取值': ('e160_vh', 'e057首轮池', None),
    'e057+形状+取值': ('e160_both', 'e057首轮池', None),
    'e057 按轮分工': ('e161_split', 'e057首轮池', None),
    'e055+形状': ('e160_shape_e055fp', 'e055首轮池', 'e160d_shape_e055fp'),
    'e005+形状': ('e160_shape_e005', 'e005', 'e160d_shape_e005'),
    'e007+形状': ('e160_shape_e007', 'e007', None),
    '编辑词表+形状': ('e160_shape_compedit', '编辑词表', None),
}


def load_train():
    keys, META, SQL, _ = A.load('train')
    S = {(n, k): SQL[(n, k)] for n in A.NM for k in keys}
    for v, (runname, _, _) in VARIANTS.items():
        d = {}
        for l in open(f'src/runs/{runname}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); d[(str(t['dialog_id']), int(t['turn_id']))] = t
        with ProcessPoolExecutor(max_workers=16) as ex:
            res = dict(ex.map(rep, [(k, (d[k]['pred_sql'] or '').strip(), META[k]['db']) for k in keys], chunksize=32))
        for k in keys: S[(v, k)] = res[k]
    names = list(A.NM) + list(VARIANTS)
    jobs = sorted({(S[(n, k)], META[k]['db']) for n in names for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    CAN = {a: canon(r) for a, r in RAW.items()}

    def ok(s, k):
        g = (META[k]['gold'], META[k]['db']); c = CAN.get((s, META[k]['db']))
        if c is None or c != CAN[g]: return False
        return canon(RAW[(s, META[k]['db'])], True) == canon(RAW[g], True) if 'order by' in META[k]['gold'].lower() else True
    OK = {(n, k): ok(S[(n, k)], k) for n in names for k in keys}
    SIG = {(n, k): CAN.get((S[(n, k)], META[k]['db'])) for n in names for k in keys}
    FORM = {(n, k): float(A.E.SIGN @ A.E.form(S[(n, k)])) for n in names for k in keys}
    return keys, OK, SIG, FORM


def load_dev():
    CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
    keys, META, SQL, TSL = A.load('dev')
    S = {(n, k): SQL[(n, k)] for n in A.NM for k in keys}; OK = dict(TSL)
    t_of = {k: t for t, k in enumerate(keys)}
    avail = {}
    for v, (_, host, dev) in VARIANTS.items():
        if dev and dev in CH:
            avail[v] = VARIANTS[v]
            for k in keys:
                S[(v, k)] = CH[dev]['sql'].get(str(t_of[k]), '') or ''; OK[(v, k)] = bool(CH[dev]['ts'].get(str(t_of[k]), False))
    names = list(A.NM) + list(avail)
    jobs = sorted({(S[(n, k)], META[k]['db']) for n in names for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: CAN = {a: canon(r) for a, r in ex.map(run, jobs, chunksize=64)}
    SIG = {(n, k): CAN.get((S[(n, k)], META[k]['db'])) for n in names for k in keys}
    FORM = {(n, k): float(A.E.SIGN @ A.E.form(S[(n, k)])) for n in names for k in keys}
    return keys, OK, SIG, FORM, avail


def vote(pool, k, OK, SIG, FORM):
    g = defaultdict(list)
    for n in pool:
        if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
    if not g: return OK[(pool[0], k)]
    best = max(g, key=lambda s: (len(g[s]), -min(pool.index(n) for n in g[s])))
    r = max(g[best], key=lambda n: (FORM[(n, k)], -pool.index(n)))
    return OK[(r, k)]


def report(split, keys, OK, SIG, FORM, variants):
    base = {k: vote(A.NM, k, OK, SIG, FORM) for k in keys}
    B = set()
    for k in keys:
        c = Counter(SIG[(n, k)] for n in A.NM if SIG[(n, k)] is not None).most_common(2)
        if len(c) >= 2 and c[0][1] - c[1][1] <= 1: B.add(k)
    print(f'\n######## {split}:{len(keys)} 轮;可翻盘带 {len(B)} 轮(基准在带内答对 {sum(base[k] for k in B)})')
    print(f'  {"变体":<14}{"方式":<10}{"带内翻对":>8}{"带内翻错":>8}{"带内净":>7}{"带外翻对":>8}{"带外翻错":>8}{"总净":>6}{"带内:变体对/宿主错":>18}')
    for v, (_, host, _) in variants.items():
        for mode, pool in (('替换宿主', [v if n == host else n for n in A.NM]), ('第 9 条', list(A.NM) + [v])):
            nv = {k: vote(pool, k, OK, SIG, FORM) for k in keys}
            wi = sum(nv[k] and not base[k] for k in B); li = sum(base[k] and not nv[k] for k in B)
            wo = sum(nv[k] and not base[k] for k in keys if k not in B); lo = sum(base[k] and not nv[k] for k in keys if k not in B)
            vh = sum(OK[(v, k)] and not OK[(host, k)] for k in B); hv = sum(OK[(host, k)] and not OK[(v, k)] for k in B)
            print(f'  {v:<14}{mode:<10}{wi:>8}{li:>8}{wi-li:>+7}{wo:>8}{lo:>8}{wi+wo-li-lo:>+6}{f"{vh}/{hv}":>18}')


def main():
    keys, OK, SIG, FORM = load_train()
    report('train 镜像', keys, OK, SIG, FORM, VARIANTS)
    keys, OK, SIG, FORM, avail = load_dev()
    report('dev(仅作对照)', keys, OK, SIG, FORM, avail)


if __name__ == '__main__':
    main()
