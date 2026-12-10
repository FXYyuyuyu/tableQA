#!/usr/bin/env python3
"""e323 附:冻结池投票答错轮的错误形态(胜者 vs gold):只差取值 / 只差列名(含取值) / 只差表与连接(含前两者) / 结构不同;
另记池内有无正解。判定:sqlglot 规范化后把字面值、列名、表名依次替换为占位符再比较(大小写、别名不敏感)。"""
import json, os, sys, re
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train']
import sel as S
import sqlglot
from sqlglot import exp


def canon(sql, lit=False, col=False, tab=False):
    try: a = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    def f(n):
        if lit and isinstance(n, exp.Literal): return exp.Literal.string('V')
        if col and isinstance(n, exp.Column): return exp.column('C')
        if tab and isinstance(n, exp.Table): return exp.to_table('T')
        return n
    a = a.transform(f)
    s = a.sql(dialect='sqlite').lower()
    s = re.sub(r'\bas\s+\w+', '', s); s = re.sub(r'\b\w+\.', '', s)
    return re.sub(r'\s+', ' ', s).strip()


for name in ('cache_dev_e313b', 'cache_dev_e316cfz'):
    T = json.load(open(f'src/experiments/e273_select_train/{name}.json')); c = Counter(); n = 0
    for t in T:
        w = S.select(t, prune=False, use_route=False)
        if w['ok']: continue
        n += 1; g = t['gold']; s = w['sql']; has = any(x['ok'] for x in t['cands'])
        if canon(s, lit=True) == canon(g, lit=True) and canon(s, lit=True): k = '只差取值'
        elif canon(s, lit=True, col=True) == canon(g, lit=True, col=True) and canon(s, lit=True, col=True): k = '只差列名(±取值)'
        elif canon(s, lit=True, col=True, tab=True) == canon(g, lit=True, col=True, tab=True) and canon(s, True, True, True): k = '只差表/列/值(结构同)'
        else: k = '结构不同'
        c[k] += 1; c[k + '·池有解'] += has
    print(f'== {name}:答错 {n} 轮')
    for k in ('只差取值', '只差列名(±取值)', '只差表/列/值(结构同)', '结构不同'):
        print(f'  {k}: {c[k]} ({100*c[k]/n:.1f}%),其中池内有正解 {c[k+"·池有解"]}')
