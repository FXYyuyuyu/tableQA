#!/usr/bin/env python3
"""e324 步骤 0c:"结果指称写成字面值"的频率。追问轮胜者含 gold 没有的字符串/数字字面值，且该值出现在历史话语(含 CoSQL 系统澄清回复)或上一轮执行结果里，
而不在当前问句里 ⇒ 模型把上一轮答案(实体)硬编码成常量，而不是关系式地引用上一轮集合。统计全部追问 / 投票错 / 池内有正解 / 正解簇票数。"""
import json, os, sys, re
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train']
import sel as S
import sqlglot
from sqlglot import exp


def lits(sql):
    try: return {str(l.this).lower().strip('%') for l in sqlglot.parse_one(sql, read='sqlite').find_all(exp.Literal)} - {'', '1', '0'}
    except Exception: return set()


def prev_vals(sql, db):
    r = S.exq(sql, db) or {}
    rows = r.get('rows') or []
    return {str(v).lower() for row in rows[:50] for v in row if v is not None}


if __name__ == '__main__':
 for name, ds in (('cache_dev_e313b', 'SParC'), ('cache_dev_e316cfz', 'CoSQL')):
     T = json.load(open(f'src/experiments/e273_select_train/{name}.json'))
     W = [S.select(t, prune=False, use_route=False) for t in T]
     key = {(t['did'], t['tid']): i for i, t in enumerate(T)}; c = Counter(); ex = []
     for i, t in enumerate(T):
         if t['tid'] == 0: continue
         hist = ' '.join(T[key[(t['did'], h)]]['q'] for h in range(t['tid'])).lower(); cur = t['q'].lower()
         pv = prev_vals(W[key[(t['did'], t['tid'] - 1)]]['sql'], t['db'])
         L = lits(W[i]['sql']) - lits(t['gold'])
         hit = {v for v in L if v not in cur and (v in hist or v in pv)}
         c['追问'] += 1
         if not hit: continue
         c['胜者含历史字面值'] += 1
         if not W[i]['ok']:
             c['其中投票错'] += 1; c['其中池有解'] += any(x['ok'] for x in t['cands'])
             if ds == 'CoSQL' and len(ex) < 6: ex.append((t, W[i]['sql'], hit))
     print(ds, dict(c))
     for t, s, h in ex: print(f'  - {t["q"][:110]}\n    gold {t["gold"][:120]}\n    胜者 {s[:120]}  字面 {h}')
