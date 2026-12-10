#!/usr/bin/env python3
"""e326 步骤 19:稳健子簇内 EM 写法选择(e286 / e290 机制)用 CoSQL train + SParC train 合并重估偏好表，四缓存评估。
复用 pair_pref(build / table_of / evaluate / pick),把 em_class.load 换成四缓存;train 用按库留一表，dev 用两 train 合并全表。"""
import os, sys
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select', 'src/experiments/e149_oracle_anatomy',
                'src/experiments/e280_subcluster', 'src/experiments/e278_train_testsuite', 'src/experiments/e326_cosql_train_mirror']
import sel as S
import em_class as EC
import pair_pref as PP
from repr_gap import CACHES
EC.load = lambda name: (S, S.set_ctx(CACHES[name]()) if S.UGROUND else CACHES[name]())
if __name__ == '__main__':
    R = {nm: PP.build(nm)[1] for nm in CACHES}
    TR = R['CoSQL train'] + R['SParC train']; full = PP.table_of(TR)
    print('两 train 合并差异类型偏好([a 侧 EM 对, 另一侧 EM 对]):')
    for d, v in sorted(full.items(), key=lambda kv: -sum(kv[1])):
        if sum(v) >= 5: print(f'   {d}: {v}  a 侧对 {100*v[0]/sum(v):.0f}%')
    LO = {}
    def lodo(db):
        if db not in LO: LO[db] = PP.table_of(TR, db)
        return LO[db]
    for order, settings in (('table_first', ((0.7, 10), (0.75, 15), (0.8, 10))), ('majority_first', ((0.75, 15), (0.8, 10)))):
        PP.ORDER[0] = order
        for thr, nmin in settings:
            line = f'{order} {thr}/≥{nmin}'
            for nm, rows in R.items():
                c, a, b = PP.evaluate(S, rows, lodo if 'train' in nm else (lambda db: full), thr, nmin)
                line += f' | {nm} EM {c["EM 改对"]}/{c["EM 改错"]} TS {c["TS 改对"]}/{c["TS 改错"]} 整段 EM {a}→{b}'
            print(line, flush=True)
    PP.ORDER[0] = 'table_first'; line = '对照 e286(只写法多数)'
    for nm, rows in R.items():
        c, a, b = PP.evaluate(S, rows, lambda db: {}, 1.1, 10**9); line += f' | {nm} EM {c["EM 改对"]}/{c["EM 改错"]} TS {c["TS 改对"]}/{c["TS 改错"]} 整段 EM {a}→{b}'
    print(line)
