#!/usr/bin/env python3
"""e192 簇内选代表(用户第 1 点之二)第一步:给"胜出簇内各写法"造测试库口径的标签。
胜出簇 = e170 池简化数票胜出组(原库结果相同);簇内 ≥2 种 SQL 写法的轮才有选择。
标签(只用于打分,不进选择):把 gold 与簇内各写法一起交给 e148 区分实例生成器,造 3 个区分小库(种子 0/1/2,搜索使写法间结果尽量不同),
写法在 3 个小库上的结果(列顺序无关)都与 gold 相同 → 标"对"。dev 上用官方 test-suite 标签核对该标签器的一致率。
输出 labels_<split>.jsonl:{key, db, texts, members{text: [链]}, fz_ok{text: bool}, ts_ok{text: bool|null}}。
用法:python label.py train|dev"""
import json, os, random, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e187_answer_type', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band',
                'src/experiments/e147_train_mirror', 'src/experiments/e184_sync_gate', 'src/experiments/e148_lowvote_judge']
import kway as K

OUT = 'src/experiments/e192_within_cluster'
MODE = os.environ.get('LBL_MODE', 'full')            # full = e154 原生成器;subset = 只随机抽行(不复制行、不造 NULL / 变异)


def canon_exec(con, sql):
    try:
        import time
        t0 = time.time(); con.set_progress_handler(lambda: 1 if time.time() - t0 > 2 else 0, 5000)
        rows = [tuple('' if v is None else str(v) for v in r) for r in con.execute(sql).fetchall()]
    except Exception:
        return None
    if not rows: return ()
    cols = sorted(zip(*rows), key=lambda c: sorted(c))
    return tuple(sorted(zip(*cols)))


def fz_labels(args):
    texts, gold, db, t = args
    sqls = list(texts) + [gold]
    try: data = K.fetch_seed(db, K.tables_of(sqls), seed=t)
    except Exception: return None
    if not data: return None
    ok = {x: True for x in texts}
    for seed in (0, 1, 2):
        rng = random.Random(t * 10 + seed); best = None
        def sig_of(choose):
            con = K.build_db(data, choose); s = [canon_exec(con, q) for q in sqls]; con.close(); return s
        for trial in range(120):
            m = rng.choice([2, 3, 5, 8, 15])
            choose = {tn: [list(x) for x in rng.sample(rows, min(m, len(rows)))] for tn, (cols, rows) in data.items()}
            tabs = [tn for tn in choose if choose[tn]]
            mode = trial % 3 if MODE == 'full' else 0
            if mode == 1 and tabs:
                tn = rng.choice(tabs); choose[tn].append(list(rng.choice(choose[tn])))
            elif mode == 2 and tabs:
                tn = rng.choice(tabs); row = rng.choice(choose[tn]); ci = rng.randrange(len(row))
                pool_ = [x[ci] for x in data[tn][1]]
                row[ci] = None if rng.random() < 0.2 else rng.choice(pool_)
            s = sig_of(choose); nd = len(set(map(repr, s)))
            if best is None or nd > best[0]: best = (nd, s)
            if nd == len(set(sqls)): break
        s = best[1]
        for x, v in zip(texts, s[:-1]):
            ok[x] = ok[x] and v is not None and v == s[-1]
    return ok


def main():
    split = sys.argv[1]
    from upper import load
    keys, OK, SIG, FORM, META, SQ, pool = load(split)
    TSL = None
    if split == 'dev':
        import anatomy as A
        _, _, _, TSL = A.load('dev')                 # 官方 test-suite 标签(按链);e170 槽另取
        CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
        R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
        t_of = {(str(r['dialog_id']), r['turn_id']): t for t, r in enumerate(R)}
    items = []
    for t, k in enumerate(keys):
        g = defaultdict(list)
        for n in pool:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        if not g: continue
        w = max(g, key=lambda s: (len(g[s]), -min(pool.index(n) for n in g[s])))
        mem = defaultdict(list)
        for n in g[w]: mem[SQ[(n, k)]].append(n)
        if len(mem) < 2: continue
        ts = None
        if split == 'dev':
            ts = {}
            for x, ns in mem.items():
                n = ns[0]
                ts[x] = bool(CH['e170d_shapefirst_vhfollow']['ts'].get(str(t_of[k]), False)) if n == 'O·e170槽' else bool(TSL[(n, k)])
        items.append(dict(key=list(k), db=META[k]['db'], gold=META[k]['gold'], texts=sorted(mem), members={x: v for x, v in mem.items()},
                          cluster_ok=bool(OK[(g[w][0], k)]), ts_ok=ts, t=t))
    print(f'{split}:胜出簇内 ≥2 种写法的轮 {len(items)}', flush=True)
    with ProcessPoolExecutor(max_workers=24) as ex:
        res = list(ex.map(fz_labels, [(it['texts'], it['gold'], it['db'], it['t']) for it in items], chunksize=4))
    with open(f'{OUT}/labels_{split}' + ('' if MODE == 'full' else '_' + MODE) + '.jsonl', 'w', encoding='utf-8') as f:
        for it, r in zip(items, res):
            it['fz_ok'] = r; f.write(json.dumps(it, ensure_ascii=False) + '\n')
    print('完成', flush=True)


if __name__ == '__main__':
    main()
