#!/usr/bin/env python3
"""e210 教训 → 确定性单向改写候选:在 SParC train 全部 gold(镜像集外 + 内)上测一致率(触发时 gold 符合改写方向的比例);
并在 T1 池 train 最终答案上测触发数与改对 / 改错(改写后与 gold 原库结果比较,删 DISTINCT 口径)。"""
import json, os, re, sys
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e207_wellformed']
import sqlglot
from sqlglot import exp
import rules as RU

D = json.load(open('data/sparc/train.json'))
def sel_of(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None, None
    return t, (t if isinstance(t, exp.Select) else (t.find(exp.Select) if t else None))
c = Counter()
for dlg in D:
    db = dlg['database_id']
    for turn in dlg['interaction']:
        q = ' ' + turn['utterance'].lower() + ' '; g = turn['query']
        t, s = sel_of(g)
        if s is None: continue
        star = any(isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star)) for e in s.expressions)
        cnt = any(e.find(exp.Count) for e in s.expressions)
        # D4 全部信息
        if re.search(r'all (the )?(information|info|details)|everything about|all the data|full (information|details)', q):
            c['D4 触发'] += 1; c['D4 gold 用 *'] += star
        # D5 list/show all X(无属性词)
        if re.search(r'\b(list|show|give|display|return|what are|find)\b.{0,10}\ball\b', q) and not re.search(r'\b(name|names|id|ids|number|age|title|price|date|year|code|type|address|email|phone|count|how many)\b', q):
            c['D5 触发'] += 1; c['D5 gold 用 *'] += star
        # D3 different 不计数
        if re.search(r'\bdifferent\b', q) and not re.search(r'how many|number of|count', q):
            c['D3 触发'] += 1; c['D3 gold 无 COUNT'] += not cnt
        # D2 分组键是否为主键(多表、按名称类列分组)
        grp = s.args.get('group')
        if grp and len(list(s.find_all(exp.Join))) >= 1:
            tabs, pk, cols = RU.schema(db)
            alias = {(tb.alias_or_name or tb.name).lower(): tb.name.lower() for tb in s.find_all(exp.Table)}
            for gcol in grp.expressions:
                if not isinstance(gcol, exp.Column): continue
                tt = alias.get((gcol.table or '').lower()); 
                if not tt or tt not in pk: continue
                c['D2 分组键(多表)'] += 1; c['D2 gold 分组键为主键'] += gcol.name.lower() in pk[tt]
print('SParC train 全部 gold:')
for a, b, nm in (('D4 触发', 'D4 gold 用 *', '全部信息 → *'), ('D5 触发', 'D5 gold 用 *', 'list/show all X(无属性词)→ *'),
                 ('D3 触发', 'D3 gold 无 COUNT', 'different(无 how many)→ 不计数'), ('D2 分组键(多表)', 'D2 gold 分组键为主键', '多表分组键为主键')):
    print(f'  {nm:<34} 触发 {c[a]:>4};gold 一致 {100*c[b]/max(c[a],1):.1f}%')
