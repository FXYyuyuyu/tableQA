#!/usr/bin/env python3
"""e309 J5:"输出外键 id 而不是被引用实体的名称"。外层 SELECT 中有列是外键源列(tables.json foreign_keys 的源端,不是本表主键),
且问句不含 id / ids / number / code / 编号类词 ⇒ 开火。报:gold 自身开火率;候选与复刻栈提交开火时 TS 错率(基率对照);
开火候选所在簇被池中其他簇替换的可能(池中是否有同轮未开火且 TS 对的候选)。train 自造测试库 / dev 官方。"""
import json, os, re, sys
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e286_em_select')]
import sqlglot
from sqlglot import exp
TB = {t['db_id']: t for t in json.load(open(os.path.join(REPO, 'data/sparc/tables.json')))}
IDQ = re.compile(r'\b(id|ids|number|numbers|code|codes|identifier|key)\b', re.I)


def fk_src(db):
    t = TB[db]; tabs = [x.lower() for x in t['table_names_original']]; cols = t['column_names_original']
    pk = set(t['primary_keys']) if all(isinstance(p, int) for p in t['primary_keys']) else {p for p in t['primary_keys'] if isinstance(p, int)}
    return {(tabs[cols[a][0]], cols[a][1].lower()) for a, b in t['foreign_keys'] if a not in pk}


def fires(sql, q, db):
    if IDQ.search(q or ''): return False
    try: a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return False
    s = a if isinstance(a, exp.Select) else a.find(exp.Select)
    if s is None: return False
    al = {(t.alias_or_name or t.name).lower(): t.name.lower() for t in s.find_all(exp.Table) if t.find_ancestor(exp.Select) is s}
    F = fk_src(db); single = next(iter(al.values())) if len(set(al.values())) == 1 else None
    for e in s.expressions:
        e2 = e.this if isinstance(e, exp.Alias) else e
        if not isinstance(e2, exp.Column): continue
        tn = al.get((e2.table or '').lower()) if e2.table else single
        if tn and (tn, e2.name.lower()) in F: return True
    return False


def main():
    import em_class as EC
    for sp in ('train', 'dev'):
        S, T = EC.load(sp)
        c = Counter()
        for t in T:
            c['gold 开火'] += fires(t['gold'], t['q'], t['db'])
            ch = S.select(t)
            for x in t['cands']:
                if not x['sql']: continue
                f = fires(x['sql'], t['q'], t['db']); c[('cand', f, 'n')] += 1; c[('cand', f, 'err')] += not x['ok']
            f = fires(ch['sql'], t['q'], t['db']); c[('sub', f, 'n')] += 1; c[('sub', f, 'err')] += not ch['ok']
            if f:
                alt = [x for x in t['cands'] if x['sql'] and not fires(x['sql'], t['q'], t['db'])]
                c['提交开火且池中有未开火候选'] += bool(alt); c['其中有 TS 对的'] += any(x['ok'] for x in alt)
                c['提交开火且提交对'] += ch['ok']
        n = len(T)
        print(f'== {sp}:{n} 轮;gold 自身开火 {c["gold 开火"]}({100*c["gold 开火"]/n:.1f}%)')
        for lv, nm in (('cand', '候选'), ('sub', '复刻栈提交')):
            a, b = c[(lv, True, 'n')], c[(lv, False, 'n')]
            print(f'   {nm}:开火 {a}({100*a/max(a+b,1):.1f}%),开火时 TS 错 {100*c[(lv, True, "err")]/max(a,1):.1f}%;未开火时错 {100*c[(lv, False, "err")]/max(b,1):.1f}%')
        print(f'   提交开火 {c[("sub", True, "n")]}:提交本身对 {c["提交开火且提交对"]};池中有未开火候选 {c["提交开火且池中有未开火候选"]},其中有 TS 对的 {c["其中有 TS 对的"]}')


if __name__ == '__main__':
    main()
