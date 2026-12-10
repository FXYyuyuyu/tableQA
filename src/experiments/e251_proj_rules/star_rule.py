#!/usr/bin/env python3
"""e251 SELECT * 习惯改写(train 设计)。动机:两划分池答案都少写 *(train 漏 32 / 误 16,dev 漏 47 / 误 15)。
规则 S*:单表或实体表明确时,若 (1) 问句是"问实体本身"(which/what are/what is the/show/list/find/give/who 开头,或 those/them 型追问),
(2) 问句里出现实体表名(单复数),(3) SELECT 只有该表的 1 个列且是名称 / 主键 / 标识类列,(4) 问句没有点名该列(name/id/number/code 等词) → 改成 SELECT *
(多表连接时 gold 也常写 SELECT *,故连接时同样改成 *)。变体:S*1 只首轮;S*a 首轮 + 追问。
报 触发 / 修好 / 改坏(官方语义)。用法:star_rule.py train|dev [in.sql out.sql]"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sqlglot
from sqlglot import exp

TB = {t['db_id']: t for t in json.load(open('data/sparc/tables.json'))}
ASK = re.compile(r"^\s*(which|what are|what is the|what were|what was the|show|list|find|give|display|return|get|tell me|who)\b", re.I)
REFQ = re.compile(r"\b(those|these|them|they|ones)\b", re.I)
NAMEQ = re.compile(r"\b(name|names|id|ids|number|numbers|code|codes|title|titles|called)\b", re.I)


def sing(w):
    w = w.lower()
    for a, b in (('ies', 'y'), ('ses', 's'), ('s', '')):
        if w.endswith(a) and len(w) > len(a) + 2: return w[: -len(a)] + b
    return w


def words(s): return {sing(x) for x in re.findall(r'[a-z]+', (s or '').lower().replace('_', ' '))}


def keyish(db, tab, col):
    t = TB[db]; tabs = [x.lower() for x in t['table_names_original']]
    pk = set()
    for p in t['primary_keys']:
        for j in (p if isinstance(p, list) else [p]):
            ti, c = t['column_names_original'][j]; pk.add((tabs[ti], c.lower()))
    c = col.lower()
    return (tab, c) in pk or c.endswith('name') or c in ('name', 'title') or c.endswith('_id') or c.endswith('id') or c.endswith('no') or c.endswith('code')


def rewrite(sql, q, db, first_only, turn):
    if first_only and turn > 0: return None
    if not (ASK.search(q) or (turn > 0 and REFQ.search(q))): return None
    try: t = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return None
    if not isinstance(t, exp.Select) or len(t.expressions) != 1 or t.args.get('group') or t.find(exp.AggFunc) and t.expressions[0].find(exp.AggFunc): return None
    e = t.expressions[0]; e = e.this if isinstance(e, exp.Alias) else e
    if not isinstance(e, exp.Column) or isinstance(e.this, exp.Star): return None
    tabs = [tb for tb in t.find_all(exp.Table) if tb.find_ancestor(exp.Select) is t]
    al = {(tb.alias_or_name or tb.name).lower(): tb.name.lower() for tb in tabs}
    tab = al.get(e.table.lower()) if e.table else (tabs[0].name.lower() if len(tabs) == 1 else None)
    if tab is None: return None
    qw = words(q)
    if not (words(tab) & qw): return None                     # 问句点到实体表
    if NAMEQ.search(q) or (words(e.name) - {'id', 'name'}) & qw: return None   # 问句点名了该列
    if not keyish(db, tab, e.name): return None
    t.set('expressions', [exp.Star()]); t.set('distinct', None)
    return t.sql(dialect='sqlite')


def judge(a):
    s, g, db, split = a
    if split == 'dev':
        from first_error import ts
        return bool(ts((s, g, db)))
    import nodistinct as N
    from transform_probe import canon
    p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)


def main():
    split = sys.argv[1]
    if split == 'train':
        rows = [json.loads(l) for l in open('src/experiments/e248_ops_check/train_pool_vote.jsonl')]
        tr = sorted(map(json.loads, open('src/runs/e216_e055fp_firstA/traces.jsonl')), key=lambda t: (int(t['dialog_id']), t['turn_id']))
        Q = [t['question'] for t in tr]; TU = [t['turn_id'] for t in tr]
        for fo in (True, False):
            cand = [(i, rewrite(r['pred_sql'], Q[i], r['db_id'], fo, TU[i])) for i, r in enumerate(rows)]
            cand = [(i, s) for i, s in cand if s]
            with ProcessPoolExecutor(16) as ex:
                a = list(ex.map(judge, [(rows[i]['pred_sql'], rows[i]['gold'], rows[i]['db_id'], 'train') for i, _ in cand]))
                b = list(ex.map(judge, [(s, rows[i]['gold'], rows[i]['db_id'], 'train') for i, s in cand]))
            w = sum(y and not x for x, y in zip(a, b)); l = sum(x and not y for x, y in zip(a, b))
            print(f'train {"S*1 只首轮" if fo else "S*a 首轮+追问"}:触发 {len(cand)},修好 {w} / 改坏 {l}')
            for (i, s), x, y in list(zip(cand, a, b))[:8]:
                print(f'   {"+" if y and not x else "-" if x and not y else "="} {Q[i]}\n      {rows[i]["pred_sql"]}\n      G: {rows[i]["gold"]}')
    else:
        R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
        by = defaultdict(dict)
        for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
        lines = [l.rstrip('\n') for l in open(sys.argv[2], encoding='utf-8')]; it = iter(lines); subs = []
        for i in range(max(by) + 1):
            if i > 0: next(it)
            for j in sorted(by.get(i, {})): subs.append(next(it))
        fo = os.environ.get('FIRST_ONLY', '1') == '1'
        new = [rewrite(s, r['question'], r['db_id'], fo, r['turn_id']) or s for s, r in zip(subs, R)]
        print(f'dev 改写 {sum(a != b for a, b in zip(subs, new))} 轮')
        it = iter(new)
        with open(sys.argv[3], 'w', encoding='utf-8') as f:
            for i in range(max(by) + 1):
                if i > 0: f.write('\n')
                for j in sorted(by.get(i, {})): f.write(next(it) + '\n')


if __name__ == '__main__':
    main()
