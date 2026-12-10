#!/usr/bin/env python3
"""e154-B:簇内换代表(对冲"原库执行相同、测试库语义不同")。dev,预注册、无可调参数。

现役规则选出簇与代表后,若选中簇内有 ≥2 种不同 SQL 写法:
  理想上限  IDEAL:按官方 test-suite 各库上的联合执行签名把簇内成员再细分,取成员最多的子组(平票保留原代表)。
                    ——只作上限,部署不可用(测试库属于评测)。
  可部署    FUZZ :不碰测试库;用 e148 的 k 路最小区分实例生成器,以簇内不同写法为对象、种子 0/1/2 各造一个小库,
                    按 3 个小库上的联合结果再细分,取成员最多的子组(平票保留原代表)。
子组内代表仍按写法先验(与部署一致)。gold 只用于打分(官方 test-suite 标签 = chan_eval)。
"""
import glob, json, os, random, sqlite3, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = ['src/experiments/e149_oracle_anatomy', 'src/experiments/e148_lowvote_judge']
import anatomy as A
from transform_probe import canon, run
import kway as K

TSDIR = os.path.join(A.DD, 'database-testsuite')


def ts_sig(args):
    """各 test-suite 库上的联合执行签名(只作理想上限)。"""
    sqls, db = args
    dbs = sorted(glob.glob(os.path.join(TSDIR, db, '*.sqlite')))
    out = []
    for s in sqls:
        sig = []
        for p in dbs:
            try:
                con = sqlite3.connect(f'file:{p}?mode=ro', uri=True); con.text_factory = lambda b: b.decode(errors='ignore')
                t0 = time.time(); con.set_progress_handler(lambda: 1 if time.time() - t0 > 3 else 0, 10000)
                sig.append(canon([tuple(r) for r in con.execute(s).fetchall()])); con.close()
            except Exception: sig.append(None)
        out.append(tuple(sig))
    return out


def fuzz_sig(args):
    """3 个自造区分小库上的联合执行签名(可部署:只用原库内容与候选 SQL)。"""
    sqls, db, t = args
    try: data = K.fetch_seed(db, K.tables_of(sqls), seed=t)
    except Exception: return [()] * len(sqls)
    if not data: return [()] * len(sqls)
    sigs = [[] for _ in sqls]
    for seed in (0, 1, 2):
        rng = random.Random(t * 10 + seed); best = None
        def sig_of(choose):
            con = K.build_db(data, choose); s = [K.exec_on(con, q) for q in sqls]; con.close(); return s
        for trial in range(120):
            m = rng.choice([2, 3, 5, 8, 15])
            choose = {tn: [list(x) for x in rng.sample(rows, min(m, len(rows)))] for tn, (cols, rows) in data.items()}
            tabs = [tn for tn in choose if choose[tn]]
            mode = trial % 3
            if mode == 1 and tabs:                                   # 复制一行:暴露多重性
                tn = rng.choice(tabs); choose[tn].append(list(rng.choice(choose[tn])))
            elif mode == 2 and tabs:                                 # 变异一个取值:暴露取值挂列 / 键选择
                tn = rng.choice(tabs); row = rng.choice(choose[tn]); ci = rng.randrange(len(row))
                pool = [x[ci] for x in data[tn][1]]
                row[ci] = None if rng.random() < 0.2 else rng.choice(pool)
            nd = K.n_distinct(sig_of(choose))
            if best is None or nd > best[0]: best = (nd, choose)
            if nd == len(set(sqls)): break
        s = sig_of(best[1]) if best else [None] * len(sqls)
        for i, x in enumerate(s): sigs[i].append(x)
    return [tuple(x) for x in sigs]


def main():
    keys, META, SQL, TSL = A.load('dev')
    jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in A.NM for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    CAN = {a: canon(r) for a, r in RAW.items()}
    form = lambda n, k: (float(A.E.SIGN @ A.E.form(SQL[(n, k)])), -A.NM.index(n))
    SEL = {}; tasks = []
    for t, k in enumerate(keys):
        g = defaultdict(list)
        for n in A.NM:
            c = CAN.get((SQL[(n, k)], META[k]['db']))
            if c is not None: g[c].append(n)
        if not g: SEL[k] = (A.NM[0], []); continue
        best = max(g, key=lambda c: (len(g[c]), -min(A.NM.index(n) for n in g[c])))
        mem = g[best]; rep = max(mem, key=lambda n: form(n, k))
        SEL[k] = (rep, mem)
        texts = sorted({SQL[(n, k)] for n in mem})
        if len(texts) >= 2: tasks.append((t, k, texts))
    print(f'dev {len(keys)} 轮;选中簇内有 ≥2 种写法的轮 {len(tasks)}')
    with ProcessPoolExecutor(max_workers=16) as ex:
        TS = list(ex.map(ts_sig, [(texts, META[k]['db']) for t, k, texts in tasks], chunksize=1))
        FZ = list(ex.map(fuzz_sig, [(texts, META[k]['db'], t) for t, k, texts in tasks], chunksize=1))
    base = sum(TSL[(SEL[k][0], k)] for k in keys)
    for name, SIGS in (('IDEAL(测试库,上限)', TS), ('FUZZ(自造区分库,可部署)', FZ)):
        new = dict((k, SEL[k][0]) for k in keys); changed = win = loss = 0
        for (t, k, texts), sig in zip(tasks, SIGS):
            s_of = dict(zip(texts, sig)); rep, mem = SEL[k]
            grp = defaultdict(list)
            for n in mem: grp[s_of[SQL[(n, k)]]].append(n)
            sizes = sorted((len(v) for v in grp.values()), reverse=True)
            if len(grp) < 2 or (len(sizes) > 1 and sizes[0] == sizes[1]): continue      # 未拆开或平票:保留原代表
            top = max(grp.values(), key=len)
            if rep in top: continue
            nr = max(top, key=lambda n: form(n, k)); new[k] = nr; changed += 1
            a, b = TSL[(rep, k)], TSL[(nr, k)]; win += (b and not a); loss += (a and not b)
        tot = sum(TSL[(new[k], k)] for k in keys)
        print(f'  {name:<26} 改代表 {changed:>3} 轮:改对 {win} / 改错 {loss};QM-TS {100*base/len(keys):.2f} → {100*tot/len(keys):.2f}({100*(tot-base)/len(keys):+.2f}pp)')


if __name__ == '__main__':
    main()
