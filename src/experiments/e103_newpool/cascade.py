#!/usr/bin/env python3
"""多轮是不是真正的瓶颈?—— 级联(上一轮错 → 本轮错)与对话级损失的来源分解。

每条路线(官方 test-suite 逐轮正确性,取自 dev_ts.txt):
  - 按轮次深度的正确率(第 0 轮 = 单轮能力)
  - P(本轮对 | 上轮对) vs P(本轮对 | 上轮错);级联倍数 = P(错|上错) / P(错|上对)
  - 对话级:实际 IM / 独立假设下的 IM / 若消除级联(后续轮都按"上一轮正确"时的正确率)的 IM
  - 失败对话的首错位置、首错之后的恢复率
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from mtsql.common import bootstrap_paths
bootstrap_paths()
from mtsql.data.loader import load_dialogues

RUNS = [('r1 标注行·用词类比', 'r1_labelled_lexical_27b', '自身完整输出'),
        ('r2 骨架优先·语义类比', 'r2_skeleton_semantic_27b', '自身完整输出'),
        ('r4 结构蓝图·同型类比', 'r4_blueprint_iso_27b', '自身完整输出'),
        ('e057 检索k6-向量', 'e057_retr_embed_27b', '自身完整输出'),
        ('e005 不展开·完整输出', 'e005_full_qwen_27b', '自身完整输出'),
        ('e007 不展开+约定', 'e007_mult_qwen_27b', '自身完整输出'),
        ('e020 检索k2-同构', 'e020_think_iso_retrieval_27b', '自身完整输出'),
        ('r3 计划分解·状态历史', 'r3_plan_state_27b', '状态块'),
        ('r5 执行反馈重推', 'r5_execfeedback_27b', '执行结果'),
        ('r6 不展开·仅问句', 'r6_nothink_nlonly_27b', '仅问句'),
        ('e043 展开·仅问句', 'e043_nlonly_27b', '仅问句')]

dev = load_dialogues('sparc', 'dev')
L = [len(d['interaction']) for d in dev]
print(f'{len(dev)} 段对话 / {sum(L)} 轮;轮数分布 ' +
      ' '.join(f'{k}轮:{L.count(k)}' for k in sorted(set(L))))


CACHES = [('src/experiments/e103_newpool/cache27.jsonl',
           ['r1_labelled_lexical_27b', 'r2_skeleton_semantic_27b', 'r3_plan_state_27b',
            'r4_blueprint_iso_27b', 'r5_execfeedback_27b', 'r6_nothink_nlonly_27b']),
          ('src/experiments/e103_newpool/cache27_old.jsonl',
           ['r1_labelled_lexical_27b', 'e057_retr_embed_27b', 'e005_full_qwen_27b',
            'e007_mult_qwen_27b', 'e020_think_iso_retrieval_27b', 'e043_nlonly_27b'])]
_OK = {}
for _p, _runs in CACHES:
    for _l in open(_p, encoding='utf-8'):
        _r = json.loads(_l)
        for _run, _c in zip(_runs, _r['cands']):
            _OK.setdefault(_run, {})[(int(_r['dialog_id']), _r['turn_id'])] = bool(_c['ts'])


def fails(run):
    """逐轮 test-suite 正确性取自缓存(修复后 SQL,与池级分析同一把尺子)。
    不解析 dev_ts.txt:该报告同时列出精确匹配失败与执行失败,按 id 计数会把前者误算作错。"""
    return {k for k, v in _OK[run].items() if not v}


print(f'\n{"路线":<18}{"历史":<8}{"QM":>6}{"IM":>6}{"第0轮":>7}{"第1轮":>7}{"第2轮":>7}{"≥3轮":>7}'
      f'{"上对→对":>8}{"上错→对":>8}{"级联倍数":>8}{"IM独立":>8}{"IM无级联":>9}{"首错在0轮":>9}{"错后恢复":>8}')
agg = defaultdict(list)
for tag, run, hist in RUNS:
    F = fails(run)
    ok = {(i, j): (i, j) not in F for i, d in enumerate(dev) for j in range(len(d['interaction']))}
    dep = defaultdict(list); oo = []; ow = []
    for (i, j), v in ok.items():
        dep[min(j, 3)].append(v)
        if j >= 1:
            (oo if ok[(i, j - 1)] else ow).append(v)
    acc = {k: float(np.mean(v)) for k, v in dep.items()}
    p_oo, p_ow = float(np.mean(oo)), float(np.mean(ow))
    mult = (1 - p_ow) / max(1 - p_oo, 1e-9)
    qm = float(np.mean(list(ok.values())))
    im = float(np.mean([all(ok[(i, j)] for j in range(len(d['interaction']))) for i, d in enumerate(dev)]))
    im_ind = float(np.mean([np.prod([acc[min(j, 3)] for j in range(len(d['interaction']))]) for d in dev]))
    im_nc = float(np.mean([acc[0] * p_oo ** (len(d['interaction']) - 1) for d in dev]))
    first0 = rec = 0; nfail = 0; after = []
    for i, d in enumerate(dev):
        vs = [ok[(i, j)] for j in range(len(d['interaction']))]
        if all(vs):
            continue
        nfail += 1
        fe = vs.index(False)
        first0 += fe == 0
        after += vs[fe + 1:]
    print(f'{tag:<16}{hist:<8}{100*qm:6.2f}{100*im:6.2f}{100*acc[0]:7.2f}{100*acc[1]:7.2f}{100*acc[2]:7.2f}'
          f'{100*acc[3]:7.2f}{100*p_oo:8.1f}{100*p_ow:8.1f}{mult:8.2f}{100*im_ind:8.2f}{100*im_nc:9.2f}'
          f'{100*first0/nfail:8.1f}%{100*np.mean(after):7.1f}%')
    agg[hist].append((qm, im, p_oo, p_ow, mult))

print('\n=== 按历史表示汇总(均值)===')
for h, v in agg.items():
    a = np.array(v)
    print(f'  {h:<8} {len(v)} 条 | QM {100*a[:,0].mean():.2f} | IM {100*a[:,1].mean():.2f} | '
          f'上对→对 {100*a[:,2].mean():.1f}% | 上错→对 {100*a[:,3].mean():.1f}% | 级联倍数 {a[:,4].mean():.2f}')
