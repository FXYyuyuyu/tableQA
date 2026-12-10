#!/usr/bin/env python3
"""路线 5(执行反馈)为什么最差?—— 检验"整段重写、丢掉上一轮 SQL 锚点"这一机制。

每条路线、每个 j≥1 轮:
  - 与**自己上一轮 SQL** 的相似度(规范化 token 序列的 difflib 比率),对照 gold 相邻两轮的相似度
  - 上一轮对 / 错 条件下本轮的正确率(官方 test-suite,取自 dev_ts.txt)
  - 丢锚:gold 两轮表集合不变、本路线上一轮正确,本轮却换了表集合
  - 小改轮重写:gold 两轮相似度 ≥0.8(只需小改)、上一轮正确,本轮与上一轮相似度 <0.6
路线 5 另按"上一轮执行结果"类型(报错 / 空 / 非空)分组,与锚点路线 1 在同一批轮上对照。
"""
import difflib, json, re
import numpy as np
from collections import defaultdict

RUNS = [('r1 标注行·用词类比', 'r1_labelled_lexical_27b'),
        ('r5 执行反馈重推', 'r5_execfeedback_27b'),
        ('r3 计划分解·状态历史', 'r3_plan_state_27b'),
        ('r6 不展开·仅问句', 'r6_nothink_nlonly_27b'),
        ('e043 展开·仅问句', 'e043_nlonly_27b'),
        ('e005 不展开·完整输出', 'e005_full_qwen_27b')]


_CACHES = [('src/experiments/e103_newpool/cache27.jsonl',
            ['r1_labelled_lexical_27b', 'r2_skeleton_semantic_27b', 'r3_plan_state_27b',
             'r4_blueprint_iso_27b', 'r5_execfeedback_27b', 'r6_nothink_nlonly_27b']),
           ('src/experiments/e103_newpool/cache27_old.jsonl',
            ['r1_labelled_lexical_27b', 'e057_retr_embed_27b', 'e005_full_qwen_27b',
             'e007_mult_qwen_27b', 'e020_think_iso_retrieval_27b', 'e043_nlonly_27b'])]
_OK = {}
for _p, _runs in _CACHES:
    for _l in open(_p, encoding='utf-8'):
        _r = json.loads(_l)
        for _run, _c in zip(_runs, _r['cands']):
            _OK.setdefault(_run, {})[(str(_r['dialog_id']), _r['turn_id'])] = bool(_c['ts'])


def fails(run):
    """逐轮 test-suite 正确性取自缓存(修复后 SQL)。不解析 dev_ts.txt:该报告同时列出
    精确匹配失败与执行失败,按 id 计数会把前者误算作错。"""
    return {k for k, v in _OK[run].items() if not v}


def traces(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    return d


_TOK = re.compile(r"'[^']*'|\"[^\"]*\"|[a-z_][a-z0-9_]*|\d+(?:\.\d+)?|[^\s\w]")


def toks(s):
    return _TOK.findall((s or '').lower())


def sim(a, b):
    return difflib.SequenceMatcher(None, toks(a), toks(b), autojunk=False).ratio()


def tables(s):
    return frozenset(re.findall(r'\b(?:from|join)\s+([a-z_][a-z0-9_]*)', (s or '').lower()))


ref = traces(RUNS[0][1])
keys = sorted((k for k in ref if k[1] >= 1), key=lambda k: (int(k[0]), k[1]))
prev = lambda k: (k[0], k[1] - 1)
gsim = {k: sim(ref[k]['gold'], ref[prev(k)]['gold']) for k in keys}
gkeep = {k: tables(ref[k]['gold']) == tables(ref[prev(k)]['gold']) for k in keys}
print(f'j≥1 轮次 {len(keys)} | gold 相邻两轮相似度均值 {np.mean(list(gsim.values())):.3f} '
      f'| gold 表集合不变占 {100*np.mean(list(gkeep.values())):.1f}% '
      f'| gold 只需小改(相似度≥0.8)占 {100*np.mean([v >= 0.8 for v in gsim.values()]):.1f}%')

print(f'\n{"路线":<20}{"j≥1正确率":>9}{"与上轮相似":>9}{"上轮对→本轮对":>12}{"上轮错→本轮对":>12}'
      f'{"丢锚率":>8}{"小改轮重写率":>11}{"小改轮正确率":>11}')
T_all, F_all = {}, {}
for tag, run in RUNS:
    T, F = traces(run), fails(run)
    T_all[run], F_all[run] = T, F
    ok = lambda k: k not in F
    S, aP, aW, lost, rw, sacc = [], [], [], [], [], []
    for k in keys:
        p = prev(k)
        s = sim(T[k]['pred_sql'], T[p]['pred_sql']); S.append(s)
        (aP if ok(p) else aW).append(ok(k))
        if ok(p) and gkeep[k]:
            lost.append(tables(T[k]['pred_sql']) != tables(T[p]['pred_sql']))
        if ok(p) and gsim[k] >= 0.8:
            rw.append(s < 0.6); sacc.append(ok(k))
    print(f'{tag:<18}{100*np.mean([ok(k) for k in keys]):9.2f}{np.mean(S):9.3f}'
          f'{100*np.mean(aP):11.1f}%{100*np.mean(aW):11.1f}%{100*np.mean(lost):7.1f}%'
          f'{100*np.mean(rw):10.1f}%{100*np.mean(sacc):10.1f}%')

print('\n=== 路线 5 按"上一轮执行结果"类型分组(与路线 1 在同一批轮上对照)===')
T5, F5 = T_all['r5_execfeedback_27b'], F_all['r5_execfeedback_27b']
F1 = F_all['r1_labelled_lexical_27b']
grp = defaultdict(list)
for k in keys:
    ex = T5[prev(k)].get('exec') or {}
    g = '报错' if ex.get('status') != 'ok' else ('空结果' if not ex.get('n_rows') else '非空')
    grp[g].append(k)
for g, ks in grp.items():
    a5 = np.mean([k not in F5 for k in ks]); a1 = np.mean([k not in F1 for k in ks])
    print(f'  上一轮{g:<4} {len(ks):4d} 轮 | 路线5 {100*a5:5.1f}% | 路线1 {100*a1:5.1f}% | 差 {100*(a5-a1):+5.1f}')
w = sum(1 for k in keys if k not in F5 and k in F1); l = sum(1 for k in keys if k in F5 and k not in F1)
print(f'  j≥1 逐轮 路线5 赢/输 路线1:{w}/{l}')
