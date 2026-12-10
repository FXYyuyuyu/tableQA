#!/usr/bin/env python3
"""e330 步骤 6:schema 依据的确定性 gold 错检测(零 GPU,两数据集同规则)。
gold 中两侧都是带限定列的等值条件 a.x = b.y:
  自等(同别名同列，如 T2.actid = T2.actid)→ 'taut';
  两表不同、列名不同、未声明 x↔y 外键:沿外键链(a 引用 b)归根后不同根，且某侧列本身声明了外键 → 'contra'(与声明矛盾),否则 'nofk'(库未声明，多为合法)。
输出 gold_fk_<ds>.json(transition._dk 键 → 标记)与计数、抽样。"""
import json, os, random, sys
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO); sys.path[:0] = ['src']
import sqlglot
from sqlglot import exp
from mtsql.data.loader import load_dialogues
from mtsql.planning.transition import _dk


def fkset(ds):
    S = {}
    for d in json.load(open(f'data/{ds}/tables.json')):
        cols = [(d['table_names_original'][t].lower(), c.lower()) for t, c in d['column_names_original'] if t >= 0]
        cols = [None] + cols                                   # column_names_original 第 0 项是 *
        up = {cols[a]: cols[b] for a, b in d['foreign_keys']}   # [a, b]:a 引用 b
        def root(c, n=0, up=up):
            return root(up[c], n + 1, up) if c in up and n < 8 else c
        S[d['db_id']] = (up, root)
    return S


def flags(sql, fks):
    try:
        t = sqlglot.parse_one(sql.replace('! =', '!=').replace('> =', '>=').replace('< =', '<='), read='sqlite')
    except Exception:
        return None
    out = set()
    for sel in t.find_all(exp.Select):                         # 每个 SELECT 自己的别名表
        al = {}
        for tb in sel.find_all(exp.Table):
            al[(tb.alias_or_name or '').lower()] = tb.name.lower()
        for eq in sel.find_all(exp.EQ):
            l, r = eq.left, eq.right
            if not (isinstance(l, exp.Column) and isinstance(r, exp.Column) and l.table and r.table): continue
            a, b = (l.table.lower(), l.name.lower()), (r.table.lower(), r.name.lower())
            if a == b: out.add('taut'); continue
            ta, tb_ = al.get(a[0]), al.get(b[0])
            if not ta or not tb_ or ta == tb_ or a[1] == b[1]: continue
            up, root = fks; x, y = (ta, a[1]), (tb_, b[1])
            if root(x) == root(y): continue                     # 沿外键链同根(含直接外键)
            out.add('contra' if x in up or y in up else 'nofk')   # 引用方列声明了外键，却连到别的根
    return sorted(out)


if __name__ == '__main__':
    random.seed(0)
    for ds in ('sparc', 'cosql'):
        F = fkset(ds); res = {}; c = Counter(); ex = []
        for d in load_dialogues(ds, 'train'):
            for j, it in enumerate(d['interaction']):
                f = flags(it['query'], F.get(d['database_id'], ({}, lambda c: c)))
                c['解析失败' if f is None else ('|'.join(f) or '无')] += 1
                if f: res[_dk(it['utterance'], it['query'])] = f; ex.append((d['database_id'], it['utterance'], it['query'], f))
        json.dump(res, open(f'src/experiments/e330_clean_resources/gold_fk_{ds}.json', 'w'), ensure_ascii=False)
        print(ds, dict(c), flush=True)
        for db, q, g, f in [e for e in ex if 'nofk' not in e[3] or len(e[3]) > 1]:
            print(f'  [{db}] {f} Q: {q}\n      G: {g}')
