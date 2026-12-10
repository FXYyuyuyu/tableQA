#!/usr/bin/env python3
"""e325 步骤 2:错轮(胜者 vs gold)的最小差异类型，CoSQL 与 SParC 对照(首轮 + 追问)。
依次判定：只差 DISTINCT / 投影多列(胜者 ⊃ gold,其余同) / 投影少列 / 投影换列(列数同) / 聚合口径 / 只差 WHERE 条件(多 / 少 / 换) /
只差表连接 / 只差 GROUP·HAVING / 只差 ORDER·LIMIT / 多处不同 / 复合。"""
import json, os, sys, re
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train']; sys.path.insert(0, 'src/experiments/e324_result_ref')
import sel as S
from clause_diag import parts

AGG = re.compile(r'\b(count|sum|avg|min|max)\s*\(')


def nod(s): return frozenset(re.sub(r'\bdistinct\s+', '', x) for x in s)


def kind(p, g, ps, gs):
    if p is None or g is None: return '解析失败'
    if 'compound' in p or 'compound' in g: return '复合/集合运算'
    ds = ' distinct ' in ' ' + ps.lower() + ' '; dg = ' distinct ' in ' ' + gs.lower() + ' '
    rest = lambda x: (x['from'], x['where'], x['grp'], x['hav'], x['ord'])
    if rest(p) == rest(g) and nod(p['sel']) == nod(g['sel']) and ds != dg: return '只差 DISTINCT(胜者' + ('有' if ds else '无') + ')'
    diff = [k for k in ('sel', 'from', 'where', 'grp', 'hav', 'ord') if p[k] != g[k]]
    if diff == ['sel']:
        a, b = nod(p['sel']), nod(g['sel'])
        if a > b: return '投影多列'
        if a < b: return '投影少列'
        if any(AGG.search(x) for x in a ^ b): return '聚合口径'
        return '投影换列' if len(a) == len(b) else '投影列数不同'
    if diff == ['where']:
        return 'WHERE ' + ('多条件' if p['where'] > g['where'] else '少条件' if p['where'] < g['where'] else '换条件')
    if diff == ['from']: return '只差表(连接)'
    if set(diff) <= {'grp', 'hav'}: return '只差 GROUP/HAVING'
    if diff == ['ord']: return '只差 ORDER/LIMIT'
    if diff == []: return '同形(值/大小写)'
    return '多处:' + '+'.join(diff)


if __name__ == "__main__":
  for name, ds in (('cache_dev_e313b', 'SParC'), ('cache_dev_e316cfz', 'CoSQL')):
      T = json.load(open(f'src/experiments/e273_select_train/{name}.json'))
      c = Counter(); n = 0; multi = Counter()
      for t in T:
          w = S.select(t, prune=False, use_route=False)
          if w['ok']: continue
          n += 1; k = kind(parts(w['sql']), parts(t['gold']), w['sql'], t['gold'])
          if k.startswith('多处:'): multi[k] += 1; k = '多处不同'
          c[k] += 1; c[k + '·池有解'] += any(x['ok'] for x in t['cands'])
      print(f'== {ds} 错轮 {n}(占全部 {100*n/len(T):.1f}%)')
      for k, v in sorted(((k, v) for k, v in c.items() if '·' not in k), key=lambda x: -x[1]):
          print(f'   {k:22s} {v:4d} ({100*v/len(T):4.1f}% of 全部轮) 池有解 {c[k+"·池有解"]}')
      print('   多处细分 top:', multi.most_common(6))
