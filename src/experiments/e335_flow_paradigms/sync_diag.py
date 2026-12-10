#!/usr/bin/env python3
"""e335 用户第 3 点(零 GPU):同步共识为何 SParC 有增益、CoSQL 没有。同一组 8 链(e316 现代码)同步 / 不同步运行对照，官方 TS 判对。
A. 门控决策面(在同步运行自身的上一轮答案上，即同步器实际看到的):上一轮最大簇票数 v 分布;v≥5 时共识对率;分歧链 救(自错共识对)/ 伤(自对共识错)/ 同错。
B. 结果面(追问轮):单链平均、数票(复刻选择)、pass@8、两两一致率，同步 − 不同步;按轮次。
C. 依赖面:追问 gold 与上一轮 gold 结果相同 / 表集合不同(换题)的比例。
用法:sync_diag.py(输出到 stdout)"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src/experiments/e331_divergence_repair')
from diag import S, labels, prep, NP

POOLS = {'SParC': ('e329sr', [f'e316r_{c}' for c in ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005',
                                                    'e179d_opfirst_a7', 'e142_chainrw_bankv2']] + ['e312d_p7'], 'e316rs_'),
         'CoSQL': ('e329cr', [f'e316c_{c}' for c in ['e055fp_lesson', 'plan2', 'edit', 'e170fix', 'e005', 'a7', 'chainrw', 'compedit']], 'e316cs_')}
TAU = 5


def _p(a): return a, prep(*a)


def chain(DSN, base, run):
    tr = {(str(t['dialog_id']), str(t['turn_id'])): t['pred_sql'] or '' for t in map(json.loads, open(f'src/runs/{run}/traces.jsonl'))}
    raws = [(tr[(str(t['did']), str(t['tid']))], t['db']) for t in base]
    with ProcessPoolExecutor(NP) as ex: P = dict(ex.map(_p, sorted(set(raws)), chunksize=16))
    out = [dict(raw=r, sql=P[(r, db)][0], r4=P[(r, db)][1]) for r, db in raws]
    L = labels(f'{DSN} dev', {(c['sql'], t['gold'], t['db']) for c, t in zip(out, base)})
    for c, t in zip(out, base):
        c['ok'] = bool(c['sql']) and L.get((c['sql'], t['gold'], t['db']), False)
        c['sig'] = (S.exq(c['sql'], t['db']) or {}).get('sig') if c['sql'] else None
    return out


def tabs(sql):
    return frozenset(x.lower() for x in re.findall(r'(?i)\b(?:from|join)\s+([a-z_][a-z0-9_]*)', sql or ''))


def pool(DSN, base, runs):
    C = [chain(DSN, base, r) for r in runs]
    T = S.set_ctx([dict(t, cands=[dict(c, slot=k) for k, c in enumerate(cs)]) for t, cs in zip(base, zip(*C))])
    W = [S.select(t, prune=False, use_route=False) for t in T]
    return T, W


def depth(t): return min(int(t['tid']), 3)


def report(DSN, base, U, S_):
    (TU, WU), (TS_, WS) = U, S_
    idx = {(str(t['did']), int(t['tid'])): i for i, t in enumerate(base)}
    print(f'\n######## {DSN}(追问轮 = 第 2 轮起;v = 上一轮 8 链最大执行簇票数;τ = {TAU})')
    # A. 决策面:用同步运行自己的上一轮答案(同步器实际替换的对象)
    for name, T in (('不同步', TU), ('同步', TS_)):
        V = Counter(); cons_ok = Counter(); act = Counter()
        for t in T:
            j = idx.get((str(t['did']), int(t['tid']) - 1))
            if j is None: continue
            p = T[j]['cands']; sigs = [c['sig'] for c in p]; cnt = Counter(s for s in sigs if s is not None)
            if not cnt: V['空'] += 1; continue
            top, v = cnt.most_common(1)[0]; V[min(v, 8)] += 1
            if v < TAU: continue
            cok = next(c['ok'] for c in p if c['sig'] == top); cons_ok[cok] += 1
            for c in p:
                if c['sig'] == top: continue
                act['救' if (cok and not c['ok']) else '伤' if (c['ok'] and not cok) else '同错' if not c['ok'] else '同对'] += 1
        n = sum(V.values()); fire = sum(V[k] for k in V if k != '空' and k >= TAU)
        print(f'  [{name}] 追问 {n} 轮;上一轮 v 分布 ' + ' '.join(f'{k}:{V[k]}' for k in sorted([k for k in V if k != "空"])) +
              f';v≥{TAU} 触发 {fire} 轮({100 * fire / n:.1f}%),共识对率 {100 * cons_ok[True] / max(1, fire):.1f}%;'
              f'分歧链 救 {act["救"]} / 伤 {act["伤"]} / 同错 {act["同错"]} / 同对(等价写法){act["同对"]}')
    # B. 结果面
    print('  结果面(追问轮)          单链均   数票   pass@8  两两一致   | 第2轮 / 第3轮 / 第4+轮 数票')
    for name, T, W in (('不同步', TU, WU), ('同步', TS_, WS)):
        F = [i for i, t in enumerate(T) if int(t['tid']) > 0]
        sc = sum(sum(c['ok'] for c in T[i]['cands']) / 8 for i in F) / len(F)
        vote = sum(W[i]['ok'] for i in F) / len(F); p8 = sum(any(c['ok'] for c in T[i]['cands']) for i in F) / len(F)
        agr = sum(sum(a['sig'] is not None and a['sig'] == b['sig'] for k, a in enumerate(T[i]['cands']) for b in T[i]['cands'][k + 1:]) / 28 for i in F) / len(F)
        byd = defaultdict(list)
        for i in F: byd[depth(T[i])].append(W[i]['ok'])
        print(f'  {name:6s}                  {100 * sc:5.1f}  {100 * vote:5.1f}  {100 * p8:5.1f}   {100 * agr:5.1f}     | ' +
              ' / '.join(f'{100 * sum(byd[d]) / len(byd[d]):.1f}(n={len(byd[d])})' for d in (1, 2, 3)))
    # 逐链追问单链
    print('  逐链追问单链 不同步 → 同步:' + ', '.join(
        f'{k}:{100 * sum(TU[i]["cands"][k]["ok"] for i in F) / len(F):.1f}→{100 * sum(TS_[i]["cands"][k]["ok"] for i in F) / len(F):.1f}' for k in range(8)))
    # 同步伤 / 救在下游:按"上一轮选择对错"分层的本轮数票
    for name, T, W in (('不同步', TU, WU), ('同步', TS_, WS)):
        G = defaultdict(list)
        for i, t in enumerate(T):
            j = idx.get((str(t['did']), int(t['tid']) - 1))
            if j is not None: G[W[j]['ok']].append(W[i]['ok'])
        print(f'  [{name}] 本轮数票对率 | 上一轮选择对 {100 * sum(G[True]) / len(G[True]):.1f}(n={len(G[True])}),上一轮选择错 {100 * sum(G[False]) / len(G[False]):.1f}(n={len(G[False])})')
    # C. 依赖面
    same = chg = n = 0
    for i, t in enumerate(base):
        j = idx.get((str(t['did']), int(t['tid']) - 1))
        if j is None: continue
        n += 1; g0, g1 = base[j], t
        s0, s1 = (S.exq(g0['gold'], g0['db']) or {}).get('sig'), (S.exq(g1['gold'], g1['db']) or {}).get('sig')
        same += s0 is not None and s0 == s1; chg += tabs(g0['gold']) != tabs(g1['gold'])
    print(f'  依赖面:追问 gold 与上一轮 gold 结果相同 {100 * same / n:.1f}%,表集合变化 {100 * chg / n:.1f}%(n={n})')


for DSN, (cache, runs, pre) in POOLS.items():
    base = json.load(open(f'src/experiments/e273_select_train/cache_dev_{cache}.json'))
    report(DSN, base, pool(DSN, base, runs), pool(DSN, base, [pre + r for r in runs]))
    sys.stdout.flush()
