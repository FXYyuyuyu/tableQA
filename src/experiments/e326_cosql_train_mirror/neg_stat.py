#!/usr/bin/env python3
"""e326 步骤 10:否定写法 —— "在连接进来的表的列上 != / <>"(负连接属性)vs "NOT IN / EXCEPT"(反连接)。gold 与胜者比例，四缓存。"""
import os, re, sys
from collections import Counter, defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
from repr_gap import CACHES
import sqlglot
from sqlglot import exp


def negjoin(sql):
    """本层有 JOIN,且 WHERE 里有 != / <> 作用在非投影表的列上。"""
    try: a = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return False
    for sel in a.find_all(exp.Select):
        if not sel.args.get('joins'): continue
        w = sel.args.get('where')
        if w is None: continue
        proj = {(c.table or '').lower() for e in sel.expressions for c in e.find_all(exp.Column)}
        for ne in w.find_all(exp.NEQ):
            if ne.find_ancestor(exp.Select) is not sel: continue
            for c in ne.find_all(exp.Column):
                if c.table and c.table.lower() not in proj: return True
    return False


anti = lambda s: bool(re.search(r'\bnot\s+in\b|\bexcept\b|\bnot\s+exists\b', s or '', re.I))
NEG = re.compile(r"\b(not|n't|other than|except|without|never|no)\b", re.I)
if __name__ == '__main__':
    for nm, f in CACHES.items():
        T = f(); W = [S.select(t, prune=False, use_route=False) for t in T]; c = Counter()
        for t, w in zip(T, W):
            if not NEG.search(t['q']): continue
            c['否定问句'] += 1
            gn, ga, pn, pa = negjoin(t['gold']), anti(t['gold']), negjoin(w['sql']), anti(w['sql'])
            c[f'gold 负连接属性'] += gn; c['gold 反连接'] += ga; c['胜者 负连接属性'] += pn; c['胜者 反连接'] += pa
            if pn: c['胜者负连接属性→gold反连接'] += ga; c['胜者负连接属性→对'] += w['ok']
            if pa: c['胜者反连接→gold负连接属性'] += gn; c['胜者反连接→对'] += w['ok']
            c['池有反连接且胜者负连接属性'] += pn and any(anti(x['sql']) for x in t['cands'])
            c['池有反连接且胜者负连接属性且反连接候选对'] += pn and any(anti(x['sql']) and x['ok'] for x in t['cands'])
        print(f'== {nm}: ' + ', '.join(f'{k} {v}' for k, v in c.items()), flush=True)
