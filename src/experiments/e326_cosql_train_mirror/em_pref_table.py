#!/usr/bin/env python3
"""e326 步骤 19b:导出两 train(CoSQL e326 + SParC e278 口径)合并的稳健子簇写法差异偏好表 → em_pref_table.json({"特征|方向": [a 侧对, 另一侧对]})。"""
import json, os, sys
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select', 'src/experiments/e149_oracle_anatomy',
                'src/experiments/e280_subcluster', 'src/experiments/e278_train_testsuite', 'src/experiments/e326_cosql_train_mirror']
import sel as S
import em_class as EC
import pair_pref as PP
from repr_gap import CACHES
EC.load = lambda name: (S, S.set_ctx(CACHES[name]()) if S.UGROUND else CACHES[name]())
if __name__ == '__main__':
    TR = PP.build('CoSQL train')[1] + PP.build('SParC train')[1]
    json.dump({f'{d[0]}|{int(d[1])}': v for d, v in PP.table_of(TR).items()}, open('src/experiments/e326_cosql_train_mirror/em_pref_table.json', 'w'), ensure_ascii=False, indent=0)
