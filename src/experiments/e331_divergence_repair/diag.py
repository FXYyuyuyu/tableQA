#!/usr/bin/env python3
"""e331 步骤 1(零 GPU):用户 10-31 三个问题的现状核算，四缓存(CoSQL/SParC × train/dev,复刻栈 sel.select 不剪枝 + U/IX/NOJ2,TS 口径)。
A. 错轮(及首错轮)里 8 候选本来就有 TS 正解 / 只有 EX 正解 / 都没有的各多少。
B. 已有修复(R1 连接、R2 取值、R4 恒空反连接;CAST 去包装两边都做)实际改了多少候选、多少轮;改对 / 改错;对整段 IM 的赢输。
C. 按轮次：数票正确率、pass@8、首错轮位置分布(给按轮次分配预算用)。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
os.environ.update(UNCAST='1', UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e278_train_testsuite', 'src/experiments/e286_em_select',
                'src/experiments/e326_cosql_train_mirror', 'src/experiments/e325_cosql_errors', 'src/experiments/e163_first_error']
import sel as S
import tsjudge as TJ
from repr_gap import CACHES
from uncast import uncast
TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')
LAB = {'CoSQL train': 'src/experiments/e326_cosql_train_mirror/ts_labels_e326.json', 'SParC train': 'src/experiments/e278_train_testsuite/ts_labels_train.json'}
OUT = 'src/experiments/e331_divergence_repair'
NP = int(os.environ.get('NP', 16))                 # 进程数(与同步任务并行时调小)


def ex_orig(a):
    """原库 EX(同 tsjudge 第一段);result_eq 置换枚举可能卡死 ⇒ 30 秒超时按判错。"""
    import signal
    def _h(*_): raise TimeoutError
    signal.signal(signal.SIGALRM, _h); signal.alarm(30)
    try: return _ex_orig(a)
    except TimeoutError: return a, False
    finally: signal.alarm(0)


def _ex_orig(a):
    sql, gold, db = a
    if not (sql or '').strip(): return a, False
    try: p, g = TJ.remove_distinct(TJ.postprocess(sql)), TJ.remove_distinct(TJ.postprocess(gold))
    except Exception: return a, False
    orig = os.path.join(REPO, 'data', 'sparc', 'database', db, db + '.sqlite')
    rp, rg = TJ.run(orig, p), TJ.run(orig, g)
    return a, bool(rp is not None and rg is not None and TJ.result_eq(rp, rg, 'order by' in g.lower()))


def judge_to(a):
    """tsjudge.judge 加 30 秒超时(train 测试库判对遇多列同值集会卡在 result_eq 置换枚举，e317 坑);超时按判错。"""
    import signal
    def _h(*_): raise TimeoutError
    signal.signal(signal.SIGALRM, _h); signal.alarm(30)
    try: return TJ.judge(a)
    except TimeoutError: return a, (False, False, 0)
    finally: signal.alarm(0)


def ts_dev(a):
    from first_error import ts
    return a, bool(ts(a))


def labels(nm, items):
    """items = {(sql, gold, db)} → TS 判对 dict。train 用自造测试库标签(缺的补判并写回),dev 用官方测试库。"""
    items = sorted(i for i in items if i[0])
    if nm in LAB:
        L = json.load(open(LAB[nm])); miss = [i for i in items if '\x1f'.join(i) not in L]
        if miss:
            with ProcessPoolExecutor(NP) as ex: L.update({'\x1f'.join(a): int(v[1]) for a, v in ex.map(judge_to, miss, chunksize=8)})
            json.dump(L, open(LAB[nm], 'w'))
        return {i: bool(L.get('\x1f'.join(i), 0)) for i in items}
    path = f'{OUT}/ts_dev_{nm.split()[0]}.json'
    L = {tuple(k.split('\x1f')): v for k, v in json.load(open(path)).items()} if os.path.exists(path) else {}
    miss = [i for i in items if i not in L]
    if miss:
        with ProcessPoolExecutor(NP) as ex: L.update(dict(ex.map(ts_dev, miss, chunksize=8)))
        json.dump({'\x1f'.join(k): v for k, v in L.items()}, open(path, 'w'))
    return {i: L[i] for i in items}


def rtype(raw, db):
    """修复类型:J 连接 / V 取值 / R4 恒空反连接(sel.rep = R1+R2,E4.r4_repair)。"""
    if not raw: return ''
    if db not in S.FS: S.FS[db] = S.full_support(db, S.SCH[db], S.TSUP)
    t = ''
    try:
        s1 = S.repair_join(raw, S.SCH[db], S.FS[db])[0] or raw
        if s1 != raw: t += 'J'
        s2 = S.repair_value(s1, S.DBP(db))[0] or s1
        if s2 != s1: t += 'V'
        if S.E4.r4_repair(s2, db)[1]: t += 'R4'
    except Exception: pass
    return t


def prep(raw, db):
    """现役候选预处理(同 sel._prep_one,UNCAST=1):R1 + R2(R2_PREC)→ R4 → 去 CAST。"""
    if not raw: return '', False
    s1 = S.rep(raw, db); s2, ch = S.E4.r4_repair(s1, db) if s1 else (s1, False)
    return uncast(s2 if ch else s1), bool(ch)


def _prep(a): return a, prep(*a)


def load(nm):
    """四缓存的候选按现役定义重新预处理并重判(缓存里 dev 候选是去 CAST 之前做的)。结果存 e331 目录。"""
    path = f'{OUT}/cands_{nm.replace(" ", "_")}.json'
    if os.path.exists(path): return S.set_ctx(json.load(open(path)))
    T = CACHES[nm]()
    with ProcessPoolExecutor(NP) as ex: P = dict(ex.map(_prep, sorted({(c['raw'], t['db']) for t in T for c in t['cands'] if c['raw']}), chunksize=16))
    for t in T:
        for c in t['cands']: c['sql'], c['r4'] = P.get((c['raw'], t['db']), ('', False))
    L = labels(nm, {(c['sql'], t['gold'], t['db']) for t in T for c in t['cands']})
    for t in T:
        for c in t['cands']: c['ok'] = bool(c['sql']) and L.get((c['sql'], t['gold'], t['db']), False)
    json.dump(T, open(path, 'w'), ensure_ascii=False)
    return S.set_ctx(T)


def metr(T, ok):
    D = defaultdict(list)
    for t, o in zip(T, ok): D[t['did']].append((t['tid'], o))
    return 100 * sum(ok) / len(ok), 100 * sum(all(o for _, o in v) for v in D.values()) / len(D), D


if __name__ == '__main__':
    for nm in CACHES:
        T = load(nm)
        B = [S.select(t, prune=False, use_route=False) for t in T]; ok = [b['ok'] for b in B]
        q, im, D = metr(T, ok)
        exl = {}
        with ProcessPoolExecutor(NP) as ex:
            exl = dict(ex.map(ex_orig, sorted({(c['sql'], t['gold'], t['db']) for t in T for c in t['cands'] if c['sql']}), chunksize=16))
        first = {}
        for d, v in D.items():
            w = [tid for tid, o in sorted(v) if not o]
            if w: first[d] = w[0]
        # ---- A
        A = Counter(); AF = Counter()
        for t, o in zip(T, ok):
            if o: continue
            k = ('有TS正解' if any(c['ok'] for c in t['cands']) else
                 '只有EX正解' if any(c['sql'] and exl.get((c['sql'], t['gold'], t['db'])) for c in t['cands']) else '都没有')
            A[k] += 1
            if first.get(t['did']) == t['tid']: AF[k] += 1
        nerr = sum(A.values()); nf = sum(AF.values())
        print(f'===== {nm}:{len(T)} 轮 {len(D)} 段 | 复刻栈 QM {q:.2f} IM {im:.2f}', flush=True)
        print(f'  A 错轮 {nerr}:有 TS 正解 {A["有TS正解"]} ({100*A["有TS正解"]/nerr:.1f}%) / 只有 EX 正解 {A["只有EX正解"]} / 都没有 {A["都没有"]} ({100*A["都没有"]/nerr:.1f}%)')
        print(f'    首错轮 {nf}:有 TS 正解 {AF["有TS正解"]} ({100*AF["有TS正解"]/nf:.1f}%) / 只有 EX 正解 {AF["只有EX正解"]} / 都没有 {AF["都没有"]}')
        # ---- B:无修复版本(只去 CAST)重新选择
        T0 = json.loads(json.dumps(T)); RT = Counter(); CL = Counter()
        raws = {}
        for t in T0:
            for c in t['cands']:
                c['sql'] = uncast(c['raw']) if c['raw'] else ''; c['r4'] = False
        L0 = labels(nm, {(c['sql'], t['gold'], t['db']) for t in T0 for c in t['cands']})
        for t, t1 in zip(T0, T):
            for c, c1 in zip(t['cands'], t1['cands']):
                c['ok'] = bool(c['sql']) and L0.get((c['sql'], t['gold'], t['db']), False)
                if c['sql'] != c1['sql']:
                    ty = rtype(c['raw'], t['db']) or '其他'; RT[ty] += 1
                    CL[(ty, '改对' if c1['ok'] and not c['ok'] else '改错' if c['ok'] and not c1['ok'] else '对→对' if c['ok'] else '错→错')] += 1
        T0 = S.set_ctx(T0)
        B0 = [S.select(t, prune=False, use_route=False) for t in T0]; ok0 = [b['ok'] for b in B0]
        q0, im0, D0 = metr(T0, ok0)
        ch = sum(b0['sql'] != b['sql'] for b0, b in zip(B0, B)); w = sum(o and not o0 for o, o0 in zip(ok, ok0)); l = sum(o0 and not o for o, o0 in zip(ok, ok0))
        dw = sum(all(o for _, o in D[d]) and not all(o for _, o in D0[d]) for d in D); dl = sum(all(o for _, o in D0[d]) and not all(o for _, o in D[d]) for d in D)
        e0 = sum(not o for o in ok0); ech = sum(1 for b0, b, o0 in zip(B0, B, ok0) if not o0 and b0['sql'] != b['sql'])
        print(f'  B 修复改动候选 {sum(RT.values())} 个(类型 {dict(RT)})')
        for ty in sorted(RT):
            print(f'    {ty:4s} ' + ' '.join(f'{k} {CL[(ty, k)]}' for k in ('改对', '改错', '错→错', '对→对')))
        print(f'    选择层：无修复 {q0:.2f}/{im0:.2f} → 有修复 {q:.2f}/{im:.2f};提交改变 {ch} 轮(其中无修复时的错轮 {ech}/{e0});轮 改对 {w} / 改错 {l};段 {dw}/{dl}', flush=True)
        # ---- C:按轮次
        by = defaultdict(lambda: [0, 0, 0])
        for t, o in zip(T, ok):
            k = min(t['tid'], 3); by[k][0] += 1; by[k][1] += o; by[k][2] += any(c['ok'] for c in t['cands'])
        fe = Counter(min(v, 3) for v in first.values())
        only0 = sum(1 for d, v in D.items() if first.get(d) == 0 and all(o for tid, o in v if tid > 0))
        print('  C 轮次 n/数票/pass@8:' + ' | '.join(f'{"t" + str(k) if k < 3 else "t3+"} {by[k][0]} {100*by[k][1]/by[k][0]:.1f}/{100*by[k][2]/by[k][0]:.1f}' for k in sorted(by)))
        print(f'    首错轮位置(错段 {len(first)}):' + ' '.join(f'{"t" + str(k) if k < 3 else "t3+"} {fe[k]}' for k in sorted(fe)) + f';只错首轮的段 {only0}', flush=True)
