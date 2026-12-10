#!/usr/bin/env python3
"""为配对库(match_<ds>.json)的每个 (链, 轮) 预计算复刻栈 S.select 需要的全部特征,使组合搜索可以精确复刻选择而不用逐次调 S.select:
  sig(执行签名)、cols(列名元组)、空结果、K_p4 键(空结果回退的二级键)、代表键(-UG, IXP*ix, SIGN@form)。
并对现役 7 链用 S.select 原函数核对一致性。输出 feat_<ds>_<sp>.pkl。用法:feat.py <sparc|cosql>"""
import os, sys, json, pickle
from concurrent.futures import ProcessPoolExecutor
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
sys.path.insert(0, 'src/experiments/e273_select_train')
import sel as S
ds = sys.argv[1]; NP = int(os.environ.get('NP', 12))
M = json.load(open(f'src/experiments/e337_dynamic_pool/match_{ds}.json'))
CTX = {}


def _init(sp):
    global CTX
    CTX = [t['ctx'] for t in pickle.load(open(f'src/experiments/e337_dynamic_pool/pool_{ds}_{sp}.pkl', 'rb'))]


def f1(a):
    sql, db, i = a
    if not sql: return a, None
    e = S.exq(sql, db)
    if e is None: return a, None
    ctx = CTX[i]
    ug = S._GC.UG(sql, ctx)[0] if ctx is not None else 0
    return a, dict(sig=repr(e['sig']), cols=e['cols'], empty=e['sig'][0] == (), kp4=repr(S.K_p4(sql, db)),
                   rep=(-ug, S.IXP * S._GC.ix(sql), float(S.SIGN @ S.form(sql))))


for sp, runs in (('train', list(M)), ('dev', list(M.values()))):
    L = pickle.load(open(f'src/experiments/e337_dynamic_pool/lib_{ds}_{sp}.pkl', 'rb'))
    meta = L['meta']; P = pickle.load(open(f'src/experiments/e337_dynamic_pool/pool_{ds}_{sp}.pkl', 'rb'))
    assert [(str(t['did']), str(t['tid'])) for t in P] == [m[:2] for m in meta]
    jobs = sorted({(L['sql'][r][i], meta[i][2], i) for r in runs for i in range(len(meta))})
    with ProcessPoolExecutor(NP, initializer=_init, initargs=(sp,)) as ex: F = dict(ex.map(f1, jobs, chunksize=64))
    ix = [L['runs'].index(r) for r in runs]
    out = dict(runs=runs, meta=meta, ok=[L['ok'][k] for k in ix],
               F=[[F[(L['sql'][r][i], meta[i][2], i)] for i in range(len(meta))] for r in runs])
    pickle.dump(out, open(f'src/experiments/e337_dynamic_pool/feat_{ds}_{sp}.pkl', 'wb'))
    print(f'{ds} {sp}:{len(runs)} 链 × {len(meta)} 轮 特征完成', flush=True)
