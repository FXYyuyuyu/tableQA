#!/usr/bin/env python3
"""e325 步骤 7(零 GPU):无依据过滤条件。WHERE 中 AND 连接的 列 = '字符串' 条件，若字面值与列名词(按 _ / 驼峰切分)都不出现在当前问句与历史问句里，
视为模型自行添加(如 IsOfficial = 'T')→ 删除该条件。先报触发面与 gold 是否也有该条件，再报池级效果(两数据集同规则)。"""
import json, os, sys, re
from concurrent.futures import ProcessPoolExecutor
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e316_paper_runs']
import sel as S, p0_core as P
import sqlglot
from sqlglot import exp


def words(name): return [w.lower() for w in re.findall(r'[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+', name or '') if len(w) > 2]


def strip_ungrounded(sql, text):
    if ' where ' not in (sql or '').lower(): return sql, []
    try: a = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return sql, []
    tl = text.lower(); drop = []
    for eq in list(a.find_all(exp.EQ)):
        col, lit = eq.this, eq.expression
        if not (isinstance(col, exp.Column) and isinstance(lit, exp.Literal) and lit.is_string): continue
        if not isinstance(eq.parent, exp.And): continue
        v = lit.this.strip().lower()
        if v and re.search(r'(?<!\w)' + re.escape(v) + r'(?!\w)', tl): continue
        if any(w in tl for w in words(col.name)): continue
        drop.append(eq.sql()); other = eq.parent.right if eq.parent.left is eq else eq.parent.left
        eq.parent.replace(other)
    return (a.sql(dialect='sqlite') if drop else sql), drop


if __name__ == '__main__':
    for name, ds in (('cache_dev_e316cfz', 'CoSQL'), ('cache_dev_e313b', 'SParC')):
        T = json.load(open(f'src/experiments/e273_select_train/{name}.json'))
        key = {(t['did'], t['tid']): i for i, t in enumerate(T)}
        txt = [' '.join(T[key[(t['did'], h)]]['q'] for h in range(t['tid'] + 1)) for t in T]
        base = np.array([bool(S.select(t, prune=False, use_route=False)['ok']) for t in T])
        ch = {}; from collections import Counter; dc = Counter()
        for i, t in enumerate(T):
            for c in t['cands']:
                n, d = strip_ungrounded(c['sql'], txt[i])
                if d: ch[(t['db'], c['sql'], t['gold'])] = n; dc.update(x.split('=')[0].strip().split('.')[-1] for x in d)
        with ProcessPoolExecutor(16) as ex: OK = dict(zip(ch, ex.map(S.jdev, [(n, g, db) for (db, s, g), n in ch.items()])))
        fix = brk = 0
        for t in T:
            for c in t['cands']:
                k = (t['db'], c['sql'], t['gold'])
                if k in OK: fix += OK[k] and not c['ok']; brk += c['ok'] and not OK[k]; c['sql'] = ch[k]; c['ok'] = OK[k]
        new = np.array([bool(S.select(t, prune=False, use_route=False)['ok']) for t in T])
        mb, mn = P.metr(T, base), P.metr(T, new); w = P.wl(T, base, new)
        print(f'== {ds}: 改写候选 {len(ch)}(改对 {fix} / 改错 {brk})| ΔQM {mn["QM"]-mb["QM"]:+.2f} ΔIM {mn["IM"]-mb["IM"]:+.2f} 轮 {w[0]}/{w[1]} 段 {w[2]}/{w[3]}')
        print('   被删列 top:', dc.most_common(10))
