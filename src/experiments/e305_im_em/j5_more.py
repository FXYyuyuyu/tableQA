#!/usr/bin/env python3
"""e305 W10 / W11 / W12 候选层面 J5:EM 改对 / 改错、TS 改对 / 改错(train 自造测试库 / dev 官方)。"""
import os, re, sys
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e305_im_em'), os.path.join(REPO, 'src/experiments/e286_em_select'),
                os.path.join(REPO, 'src/experiments/e295_dedupe')]
import w_more as W
import j5_w9 as JW
import importlib.util as _iu                          # 按文件加载 e275 的 rules.py:把 e275 目录插到 sys.path 前面会让它的 j5.py 遮蔽 e295 的 j5.py(无 __main__ 保护,导入即开进程池 → 嵌套死锁)
_sp = _iu.spec_from_file_location('e275_rules', os.path.join(REPO, 'src/experiments/e275_em_canon/rules.py')); RU = _iu.module_from_spec(_sp); _sp.loader.exec_module(RU)


def w8(sql, db):
    r = RU.j1(sql, db)
    return W._check(sql, W._fix_not(r), db) if r else None


F = {k: v for k, v in {'W8': w8, 'W10': W.w10, 'W11': W.w11, 'W12': W.w12, 'W13': W.w13, 'W13b': W.w13b, 'W14': W.w14, 'W15': W.w15}.items() if not os.environ.get('ONLY') or k in os.environ['ONLY'].split(',')}


def rw(a):
    name, sql, db = a; return a, F[name](sql, db)


def main():
    import j5 as J
    import em_class as EC
    for sp in ('train', 'dev'):
        S, T = EC.load(sp)
        base = sorted({(c['sql'], t['gold'], t['db']) for t in T for c in t['cands'] if c['sql']})
        for name in F:
            with ProcessPoolExecutor(8) as ex: RW = dict(ex.map(rw, sorted({(name, s, db) for s, g, db in base}), chunksize=16))
            hit = [(s, RW[(name, s, db)], g, db) for s, g, db in base if RW[(name, s, db)]]
            jobs = [(s, g, db) for s, r, g, db in hit] + [(r, g, db) for s, r, g, db in hit]
            J_ = J.jtrain if sp == 'train' else J.jdev
            with ProcessPoolExecutor(8) as ex: E = list(ex.map(JW.emp, jobs, chunksize=4)); TSv = list(ex.map(J_, jobs, chunksize=4))
            n = len(hit); em = [e[1][0] for e in E]
            print(f'== {sp} {name}:可改 {n};EM 改对/改错 {sum(em[n+k] and not em[k] for k in range(n))}/{sum(em[k] and not em[n+k] for k in range(n))};'
                  f'TS 改对/改错 {sum(TSv[n+k] and not TSv[k] for k in range(n))}/{sum(TSv[k] and not TSv[n+k] for k in range(n))}', flush=True)


if __name__ == '__main__':
    main()
