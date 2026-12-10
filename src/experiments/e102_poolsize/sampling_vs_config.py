#!/usr/bin/env python3
"""采样噪声 vs 推理配置:两种"多样性"的直接对照。

问题:同一提示下的重复采样,能不能造出有竞争力的不同假设?
  臂 A(采样噪声)  e021_think_selfcons_precheck:同一提示 temp=0.8 采 5 个 + greedy = 6 个
  臂 B(配置差异)  部署 8 候选:同一基座、不同推理配置
两臂用同一套度量:
  - 每轮不同执行结果(denotation)的个数
  - "全部候选给出同一个答案"的轮次占比
  - ★在最强候选答错的轮次中,其余候选**也全错**的比例 = 重复同一种误读的比例
  - oracle − 最强单候选 = 多样性带来的可用头寸
"""
import json, os, sys
import numpy as np
from collections import defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor
from t2sql.genutil import ex_correct
from mtsql.common import bootstrap_paths
bootstrap_paths()

E081 = 'src/experiments/e081_contrastive'
_EX = {}


def denot(sql, db):
    """执行结果签名;None = 执行报错。"""
    k = (db, sql)
    if k not in _EX:
        e = executor.run(sql or '', db)
        _EX[k] = None if e.status != 'ok' else (tuple(sorted(e.rows)), len(e.columns))
    return _EX[k]


def stats(name, SQL, TS, DB, n_expect):
    """SQL/TS: 每轮一个 list(候选顺序固定,第 0 个为主候选)。"""
    nt = len(SQL)
    ndist, allsame = [], 0
    for sqls, db in zip(SQL, DB):
        ds = set()
        for s in sqls:
            d = denot(s, db)
            ds.add('ERR' if d is None else d)
        ndist.append(len(ds))
        allsame += (len(ds) == 1)
    A = np.array(TS)                                  # nt × k
    main = A[:, 0]
    orc = A.any(1)
    wrong_main = ~main
    # 主候选错的轮里,其余候选也全错
    same_bias = int((wrong_main & ~orc).sum())
    print(f'\n===== {name}(每轮 {n_expect} 个候选,{nt} 轮)=====')
    print(f'  每轮不同执行结果数            {np.mean(ndist):.2f} / {n_expect}')
    print(f'  全部候选给出同一答案的轮次    {allsame} / {nt} = {100*allsame/nt:.1f}%')
    print(f'  最强(主)候选准确率           {100*main.mean():.2f}')
    print(f'  oracle(任一候选对)           {100*orc.mean():.2f}')
    print(f'  多样性可用头寸 oracle−主      {100*(orc.mean()-main.mean()):+.2f}pp')
    print(f'  ★主候选答错 {int(wrong_main.sum())} 轮,其中**全部候选都错** {same_bias} 轮 '
          f'= {100*same_bias/max(int(wrong_main.sum()),1):.1f}%  ← 重复同一种误读')
    return dict(name=name, k=n_expect, n_turns=nt, n_distinct=float(np.mean(ndist)),
                all_same_pct=100*allsame/nt, main=100*float(main.mean()),
                oracle=100*float(orc.mean()),
                repeat_bias_pct=100*same_bias/max(int(wrong_main.sum()), 1),
                n_wrong_main=int(wrong_main.sum()), n_all_wrong=same_bias)


OUT = []

# ---------- 臂 A:同一提示 × 温度采样(e021) ----------
T = [json.loads(l) for l in open('src/runs/e021_think_selfcons_precheck/traces.jsonl',
                                 encoding='utf-8')]
print(f'臂 A:e021,{len(T)} 轮,逐样本算 test-suite 正确性…', flush=True)
SQL, TS, DB = [], [], []
for i, r in enumerate(T):
    sqls = [r['pred_sql']] + list(r['candidates'])     # greedy + 5 个 temp0.8 采样
    SQL.append(sqls); DB.append(r['db_id'])
    TS.append([bool(ex_correct(s, r['gold'], r['db_id'])) for s in sqls])
    if (i + 1) % 40 == 0:
        print(f'  {i+1}/{len(T)}', flush=True)
OUT.append(stats('臂 A  同一提示 × 温度采样 0.8', SQL, TS, DB, 6))

# ---------- 臂 B:同一基座 × 不同推理配置(部署 8 候选) ----------
R = [json.loads(l) for l in open(f'{E081}/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
SQL8 = [[c['sql'] for c in r['cands']] for r in R]
TS8 = [[bool(c['ts']) for c in r['cands']] for r in R]
DB8 = [r['db_id'] for r in R]
OUT.append(stats('臂 B  同一基座 × 8 种推理配置', SQL8, TS8, DB8, 8))

# ---------- 臂 B'：只改检索超参(同为 think + 检索,k=6/4/8/2+向量) ----------
RET = [NAMES.index(n) for n in ['e055_retr_k6', 'e054_retrieval', 'e056_retr_k8', 'e057_retr_embed']]
OUT.append(stats('臂 B′ 同为 think+检索,只改超参(4 个)',
                 [[s[i] for i in RET] for s in SQL8], [[t[i] for i in RET] for t in TS8], DB8, 4))

# ---------- 臂 B″：跨推理模式的 4 个(2 检索 + 2 无think) ----------
MIX = [NAMES.index(n) for n in ['e054_retrieval', 'e057_retr_embed',
                                'e005_full_qwen', 'e007_mult_qwen']]
OUT.append(stats('臂 B″ 跨推理模式(2 检索 + 2 无think)',
                 [[s[i] for i in MIX] for s in SQL8], [[t[i] for i in MIX] for t in TS8], DB8, 4))

json.dump(OUT, open('src/experiments/e102_poolsize/sampling_vs_config.json', 'w'),
          ensure_ascii=False, indent=1)
print('\n写出 sampling_vs_config.json')
