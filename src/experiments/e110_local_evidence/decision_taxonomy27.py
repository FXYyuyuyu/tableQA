#!/usr/bin/env python3
"""e110 —— 分歧的"语义决策"划分 + 旧维度冗余检验 + 成功轮/失败轮同表(dev,离线,描述性)。
新划分:输出目标 / 筛选范围 / 统计口径 / 关联路径 / 排序截断 / 否定-交集表达形式;
"历史继承""指代"不再作为维度,改为附加在决策上的上下文属性。
线索 × 结果的交叉表本脚本不打印(等规则在训练集上定死后再评估)。"""
import json, os, re, sys, io, contextlib, itertools
import numpy as np
from collections import Counter, defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
SRC = '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e110_local_evidence/e109_core27.py'
src = open(SRC, encoding='utf-8').read()
assert "sel.args.get('from') or sel.args.get('from_')" in src
cut = src.index('# ================================================================== 视角一')
g = {'__name__': 'e109_core', '__file__': SRC}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src[:cut], 'e109_core', 'exec'), g)
import sqlglot
from sqlglot import exp
R, TS, P, WS, OK = g['R'], g['TS'], g['P'], g['WS'], g['OK']
clusters, rep, KEY, state, diff, prev_state = g['clusters'], g['rep'], g['KEY'], g['state'], g['diff'], g['prev_state']
CORE = g['CORE']; OLD = ['投影', '聚合分组', 'JOIN', '排序', '条件范围', '集合嵌套', '历史继承', '指代']
N = len(R)
HERE = os.path.dirname(os.path.abspath(__file__))


def usage(sql, db):
    use = defaultdict(set)
    try:
        ast = g['resolve'](sqlglot.parse_one(sql or '', read='sqlite'), db)
    except Exception:
        return use
    sel = g['main_select'](ast)
    if sel is None: return use
    tabs = lambda node: {c.table for c in node.find_all(exp.Column) if c.table and g['own'](c, sel)}
    for e in sel.selects: use['proj'] |= tabs(e)
    wh = sel.args.get('where')
    if wh is not None:
        use['where'] |= tabs(wh)
        for s2 in wh.find_all(exp.Select): use['where'] |= {t.name for t in s2.find_all(exp.Table) if t.name}
    for key in ('group', 'having', 'order'):
        n = sel.args.get(key)
        if n is not None: use['other'] |= tabs(n)
    for s2 in ast.find_all(exp.Select):
        if s2 is not sel and s2.find_ancestor(exp.Where) is None:
            use['setop'] |= {t.name for t in s2.find_all(exp.Table) if t.name}
    return use


DEC = ['输出目标', '筛选范围', '统计口径', '关联路径', '排序截断', '表达形式']


def decisions(W, C, L, uW, uC):
    dec, why = set(), []
    if '投影' in L: dec.add('输出目标')
    if 'JOIN' in L:
        dT = W['tables'] ^ C['tables']
        if dT:
            uses = set()
            for t in dT:
                u = uW if t in W['tables'] else uC
                if t in u['proj']: uses.add('proj')
                if t in u['where'] or t in u['setop']: uses.add('where')
                if t in u['other']: uses.add('other')
            if 'proj' in uses: dec.add('输出目标'); why.append('JOIN→输出')
            if 'where' in uses: dec.add('筛选范围'); why.append('JOIN→筛选')
            if 'other' in uses: dec.add('统计口径'); why.append('JOIN→统计')
            if not uses: dec.add('关联路径'); why.append('JOIN→仅连接')
        else:
            dec.add('关联路径'); why.append('JOIN→同表异路')
    if '条件范围' in L: dec.add('筛选范围')
    if '聚合分组' in L: dec.add('统计口径')
    if '排序' in L: dec.add('排序截断')
    if '集合嵌套' in L:
        if '表达形式不同' in L['集合嵌套'][0]: dec.add('表达形式')
        else: dec.add('筛选范围'); why.append('集合嵌套→筛选')
    return dec, why


def ctx_tags(L):
    t = set()
    for s in L.get('历史继承', []):
        if '条件' in s: t.add('条件继承分歧')
        elif '投影' in s: t.add('投影沿用分歧')
        elif '表' in s: t.add('表保留分歧')
    if '指代' in L: t.add('问句指代')
    return t


pairs, fail = [], []
for t in range(N):
    gcl = clusters(t)
    if len(gcl) < 2: continue
    r = R[t]; db = r['db_id']
    order = sorted(gcl, key=KEY(gcl), reverse=True)
    j = rep(gcl[order[1]], t)
    W = state(r['cands'][P[t]]['sql'], db); C = state(r['cands'][j]['sql'], db)
    if W is None or C is None: continue
    pv = prev_state(t)
    L = diff(W, C, pv, r['question'], r['turn_id'])
    dec, why = decisions(W, C, L, usage(r['cands'][P[t]]['sql'], db), usage(r['cands'][j]['sql'], db))
    wr, cr = TS[t][P[t]], TS[t][j]
    out = '胜出对' if wr and not cr else ('次簇对' if cr and not wr else ('都对' if wr else '都错'))
    pairs.append(dict(t=t, dialog=r['dialog_id'], turn=r['turn_id'], old=sorted(L), dec=sorted(dec), why=why,
                      ctx=sorted(ctx_tags(L)), out=out, w=P[t], r2=j, wsz=len(gcl[WS[t]]), r2sz=len(gcl[order[1]]),
                      labels=L))
n2 = len(pairs)
print(f'分歧轮(≥2 个执行结果簇)成对 {n2};结果分布 {dict(Counter(x["out"] for x in pairs))}')

# ================= 第 2 点:旧维度的冗余 =================
print('\n' + '=' * 96)
print('A. 旧维度的冗余检验(全部分歧成对,胜出 vs 次簇)')
print('=' * 96)
cnt = Counter(d for x in pairs for d in x['old'])
solo = Counter(x['old'][0] for x in pairs if len([d for d in x['old'] if d in CORE]) == 1 and len(x['old']) >= 1 and x['old'][0] in CORE)
solo = Counter()
for x in pairs:
    core = [d for d in x['old'] if d in CORE]
    if len(core) == 1: solo[core[0]] += 1
print(f"{'维度':<10}{'出现':>6}{'只此一处不同':>12}")
for d in OLD: print(f'{d:<10}{cnt[d]:>6}{solo.get(d, 0):>12}')
print('\n  条件概率 P(列 | 行)(行维度出现时,列维度同时出现的比例;n(行) ≥ 20):')
print(f"  {'':<10}" + ''.join(f'{d:>8}' for d in OLD))
for a in OLD:
    na = cnt[a]
    if na < 20: continue
    row = []
    for b in OLD:
        if a == b: row.append('    —   '); continue
        nab = sum(1 for x in pairs if a in x['old'] and b in x['old'])
        row.append(f'{100*nab/na:>7.0f}%')
    print(f'  {a:<10}' + ''.join(row))
# 构造性蕴含
def rate(cond, then):
    xs = [x for x in pairs if cond(x)]
    return len(xs), (sum(1 for x in xs if then(x)) / len(xs) if xs else float('nan'))
tests = [
 ('指代 ⇒ 历史继承 ∨ JOIN ∨ 投影', lambda x: '指代' in x['old'], lambda x: bool({'历史继承', 'JOIN', '投影'} & set(x['old']))),
 ('继承·沿用前轮投影 ⇒ 投影', lambda x: any('投影' in s for s in x['labels'].get('历史继承', [])), lambda x: '投影' in x['old']),
 ('继承·条件继承分歧 ⇒ 条件范围', lambda x: any('条件' in s for s in x['labels'].get('历史继承', [])), lambda x: '条件范围' in x['old']),
 ('继承·表保留分歧 ⇒ JOIN', lambda x: any('表' in s for s in x['labels'].get('历史继承', [])), lambda x: 'JOIN' in x['old']),
 ('历史继承 ⇒ 投影 ∨ 条件范围 ∨ JOIN', lambda x: '历史继承' in x['old'], lambda x: bool({'投影', '条件范围', 'JOIN'} & set(x['old']))),
 ('聚合分组 ⇒ 投影', lambda x: '聚合分组' in x['old'], lambda x: '投影' in x['old']),
 ('JOIN ⇒ 投影 ∨ 条件范围', lambda x: 'JOIN' in x['old'], lambda x: bool({'投影', '条件范围'} & set(x['old']))),
]
print('\n  蕴含检验:')
for name, c, th in tests:
    n_, r_ = rate(c, th); print(f'    {name:<34} n={n_:<4} 成立 {100*r_:.1f}%')

# ================= 新划分 =================
print('\n' + '=' * 96)
print('B. 按"语义决策"重新划分(多标签)')
print('=' * 96)
dc = Counter(d for x in pairs for d in x['dec'])
nd = Counter(len(x['dec']) for x in pairs)
print('  每对涉及的决策数:', {k: nd[k] for k in sorted(nd)})
print('  JOIN 差异被归到:', dict(Counter(w for x in pairs for w in x['why'] if w.startswith('JOIN'))))
print('  集合嵌套差异被归到:', dict(Counter(w for x in pairs for w in x['why'] if w.startswith('集合'))),
      '+ 表达形式', dc['表达形式'])
print('\n  上下文属性(不是维度)出现次数:', dict(Counter(c for x in pairs for c in x['ctx'])))

def outcome_table(title, groups):
    print(f"\n  {title}")
    print(f"  {'':<22}{'n':>5}{'胜出对':>7}{'次簇对':>7}{'都错':>6}{'都对':>6}{'次簇占决定性':>13}")
    for name, xs in groups:
        c = Counter(x['out'] for x in xs); n = len(xs); dec = c['胜出对'] + c['次簇对']
        sh = f"{100*c['次簇对']/dec:.1f}%" if dec else '—'
        print(f"  {name:<22}{n:>5}{c['胜出对']:>7}{c['次簇对']:>7}{c['都错']:>6}{c['都对']:>6}{sh:>13}")

outcome_table('第 3 点:每类决策同时列出成功轮(胜出对)与失败轮(次簇对 / 都错) —— 多标签',
              [(d, [x for x in pairs if d in x['dec']]) for d in DEC])
outcome_table('只涉及单一决策的成对(局部证据最干净,分级验证的第一级候选)',
              [(d, [x for x in pairs if x['dec'] == [d]]) for d in DEC])
combo = Counter(tuple(x['dec']) for x in pairs if len(x['dec']) >= 2)
outcome_table('多决策组合(前 8)', [(' + '.join(k), [x for x in pairs if tuple(x['dec']) == k]) for k, _ in combo.most_common(8)])
outcome_table('对照:全部分歧成对', [('全部', pairs)])

json.dump(dict(pairs=pairs), open(os.path.join(HERE, 'decision_pairs.json'), 'w'), ensure_ascii=False, indent=1)
print('\n写出 decision_pairs.json')
