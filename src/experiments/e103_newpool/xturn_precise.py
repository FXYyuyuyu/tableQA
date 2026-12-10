#!/usr/bin/env python3
"""跨轮结果一致性 · 精确版:只在"子集关系在语义上必然成立"的条件下使用。

xturn.py 的拆解显示:REFINE 规则在 gold "同表同投影、只加条件"的结构上成立率 97.6%,
整体只有 80.9%,失败来自三处 —— 分类器把换条件 / 换表 / 聚合也判成加条件;
对聚合投影加条件,结果值会变而不是取子集(AVG 加 WHERE 后不是原结果的子集);
ORDER BY … LIMIT 的锚本身就是截断结果。
精确版的触发条件(全部确定性、零 dev 标注):
  τ = REFINE(规则分类器),且问句不含 what about / how about / instead
  锚 SQL 与候选 SQL 都不含聚合函数 / GROUP BY / LIMIT;锚结果非空
在这些条件下校验 R_t(c) ⊆ R_{t-1};违背的簇在"有一致簇可选"时被剔除。
先在训练集 gold 上确认条件内成立率 ≥90%(事先固定),再在 dev 上端到端检验。
"""
import io, contextlib, json, os, re, sys
import numpy as np
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, HERE)
_src = open(os.path.join(HERE, 'xturn.py'), encoding='utf-8').read().split('# ================= 1.')[0]
_ns = {'__file__': os.path.join(HERE, 'xturn.py'), '__name__': 'xturn_head'}
exec(compile(_src, 'xturn_head', 'exec'), _ns)            # 复用同一套 τ 分类器 / 执行 / 对齐
tau7, res, align, _REPL, load, ci, im_of, POOLS = (_ns[k] for k in
                                                  ('tau7', 'res', 'align', '_REPL', 'load', 'ci', 'im_of', 'POOLS'))
from mtsql.data.loader import load_dialogues

_BAD = re.compile(r'\b(count|avg|sum|min|max)\s*\(|\bgroup\s+by\b|\blimit\b', re.I)


def check(q, anchor_sql, anchor_res, cand_sql, cand_res):
    """+1 / −1 / 0。只有在全部前提成立时才给出判定。"""
    if tau7(q) != 'REFINE' or _REPL.search((q or '').lower()):
        return 0
    if not anchor_sql or _BAD.search(anchor_sql) or not cand_sql or _BAD.search(cand_sql):
        return 0
    if anchor_res is None or cand_res is None or not anchor_res[1]:
        return 0
    if not cand_res[1]:
        return 1
    a = align(anchor_res, cand_res)
    return 0 if a is None else (1 if a[1] <= a[0] else -1)


# ---------- 训练集 gold 上的条件内成立率 ----------
c = Counter()
for d in load_dialogues('sparc', 'train'):
    db, it = d['database_id'], d['interaction']
    for j in range(1, len(it)):
        ps, cs = it[j - 1]['query'], it[j]['query']
        c[check(it[j]['utterance'], ps, res(ps, db), cs, res(cs, db))] += 1
hr = c[1] / max(c[1] + c[-1], 1)
print(f'训练集 gold 相邻两轮:触发 {c[1]+c[-1]} 例 | 条件内成立率 {100*hr:.1f}%(门槛 90%,事先固定)')

for pname, (cache, runs) in POOLS.items():
    NAMES, SIG, COL, FRM, TXT, TS, DLG = load(cache, sig_from_cache=False)
    R = [json.loads(l) for l in open(cache, encoding='utf-8')]
    NT = len(R)
    RES = [[res(x['sql'], r['db_id']) if x['cols'] is not None else None for x in r['cands']] for r in R]
    dl = defaultdict(list)
    for t, r in enumerate(R):
        dl[int(r['dialog_id'])].append((r['turn_id'], t))
    order = [[t for _, t in sorted(v)] for _, v in sorted(dl.items())]

    def rep_pick(t, mem):
        if len(mem) < 2:
            return min(mem)
        lv = [i for i in mem if COL[t][i] is not None]
        if len(lv) >= 2:
            cc = Counter(COL[t][i] for i in lv)
            top = max(cc.items(), key=lambda kv: kv[1])[0]
            lv = [i for i in lv if COL[t][i] == top] or mem
        else:
            lv = mem
        return max(lv, key=lambda i: (FRM[t][i], -i))

    def simulate(use_rule):
        sel = np.zeros(NT, int); fired = []
        for turns in order:
            asql = ares = None
            for t in turns:
                g = defaultdict(list)
                for i, s in enumerate(SIG[t]):
                    if s is not None:
                        g[s].append(i)
                if g:
                    reps = {s: rep_pick(t, m) for s, m in g.items()}
                    cand = list(g)
                    if use_rule and R[t]['turn_id'] > 0:
                        sc = {s: check(R[t]['question'], asql, ares, R[t]['cands'][reps[s]]['sql'],
                                       RES[t][reps[s]]) for s in cand}
                        if any(v >= 0 for v in sc.values()) and any(v < 0 for v in sc.values()):
                            keep = [s for s in cand if sc[s] >= 0]
                            b0 = max(cand, key=lambda s: (len(g[s]), -min(g[s])))
                            b1 = max(keep, key=lambda s: (len(g[s]), -min(g[s])))
                            if b0 != b1:
                                fired.append(t)
                            cand = keep
                    sel[t] = reps[max(cand, key=lambda s: (len(g[s]), -min(g[s])))]
                asql = R[t]['cands'][sel[t]]['sql'] if SIG[t][sel[t]] is not None else None
                ares = RES[t][sel[t]] if SIG[t][sel[t]] is not None else None
        return np.array([TS[t][sel[t]] for t in range(NT)], bool), fired

    base, _ = simulate(False)
    ok, fired = simulate(True)
    lo, hi, pp = ci(ok, base, DLG)
    w = int((ok & ~base).sum()); l = int((~ok & base).sum())
    print(f'【{pname}】基准 {100*base.mean():.2f} → 精确版一致性过滤 {100*ok.mean():.2f} '
          f'(IM {im_of(base, DLG):.2f}→{im_of(ok, DLG):.2f}) | Δ {100*(ok.mean()-base.mean()):+.2f} '
          f'| 改选 {len(fired)} 轮,赢/输 {w}/{l} | 95%CI [{lo:+.2f},{hi:+.2f}] | P(Δ>0) {pp:.0f}%')
