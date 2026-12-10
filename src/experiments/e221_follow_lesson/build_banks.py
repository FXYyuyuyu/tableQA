#!/usr/bin/env python3
"""e221 追问经验库两种形态(均来自 e216 bank_follow = 全 train 追问失败反思):
F1 bank_follow_free.jsonl:只保留 AST 判为与上下文无关的条目(差异成分与上一轮正确 SQL 无关),原渲染(问句 / 错误 / 教训 / 正确 SQL)。
F2 bank_follow_trans.jsonl:全部条目改为与库无关的转移形态 —— 上一轮正确 SQL、本轮正确 SQL、错误 SQL 都抽成结构骨架(表 / 列 / 值 → 占位符),
   并由 AST 确定性写出"正确改动"(相对上一轮:保留 / 增加 / 删除 / 替换哪些成分)与"错误改动";附反思教训文本。
两库都带 op(classify_op,与转移示例检索同一分桶)供分桶检索。"""
import json, os, sys
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e221_follow_lesson']
from diag import comps, label_bank, prev_gold_map
import sqlglot
from sqlglot import exp


def skel_many(sqls):
    """多条 SQL 共用一套占位符编号(表 T1.. / 列 c1.. / 值 v1..):去掉库名,但保留"前后两轮是不是同一表 / 列 / 值"的结构信息。"""
    mt, mc, mv, out = {}, {}, {}, []
    for sql in sqls:
        try: a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
        except Exception: out.append(sql); continue
        al = {}
        for t in a.find_all(exp.Table):
            nm = t.name.lower(); mt.setdefault(nm, f'T{len(mt) + 1}')
            if t.alias: al[t.alias.lower()] = mt[nm]
            t.set('this', exp.to_identifier(mt[nm])); t.set('alias', None)
        for c in a.find_all(exp.Column):
            nm = c.name.lower(); mc.setdefault(nm, f'c{len(mc) + 1}')
            c.set('this', exp.to_identifier(mc[nm])); c.set('table', exp.to_identifier(al[c.table.lower()]) if c.table and c.table.lower() in al else None)
        for l in a.find_all(exp.Literal):
            if l.is_string:
                v = l.this.lower(); mv.setdefault(v, f'v{len(mv) + 1}'); l.set('this', mv[v])
        try: out.append(a.sql(dialect='sqlite'))
        except Exception: out.append(sql)
    return out

OUT = 'src/experiments/e221_follow_lesson'
NAME = {'SEL': 'SELECT columns', 'FROM': 'tables', 'WHERE': 'WHERE conditions', 'GROUP': 'GROUP BY', 'HAVING': 'HAVING',
        'ORDER': 'ORDER BY', 'LIMIT': 'LIMIT', 'NEST': 'nested subquery', 'SETOP': 'set operation (UNION/INTERSECT/EXCEPT)'}


def change(P, C):
    """上一轮成分 P → 本轮成分 C 的结构改动描述。"""
    out = []
    for c in ('SEL', 'FROM', 'WHERE', 'GROUP', 'HAVING', 'ORDER', 'LIMIT', 'NEST', 'SETOP'):
        p, q = P[c], C[c]
        if c in ('SEL', 'FROM', 'WHERE', 'GROUP'):
            if p == q:
                if p: out.append(f'keep {NAME[c]}')
            elif not p: out.append(f'add {NAME[c]}')
            elif not q: out.append(f'drop {NAME[c]}')
            elif p < q: out.append(f'keep {NAME[c]} and add more')
            elif q < p: out.append(f'drop some {NAME[c]}')
            elif p & q: out.append(f'keep part of {NAME[c]}, replace the rest')
            else: out.append(f'replace {NAME[c]}')
        else:
            if p == q:
                if p: out.append(f'keep {NAME[c]}')
            elif not p: out.append(f'add {NAME[c]}')
            elif not q: out.append(f'drop {NAME[c]}')
            else: out.append(f'change {NAME[c]}')
    return '; '.join(out) or 'no structural change'


def main():
    B = label_bank('src/experiments/e216_first_bank/bank_follow.jsonl'); M = prev_gold_map()
    keep = lambda x: {a: x[a] for a in ('key', 'db', 'prev_q', 'q', 'gold', 'wrong', 'mistake', 'cause', 'lesson', 'steps', 'op', 'ctx')}
    n1 = n2 = 0
    with open(f'{OUT}/bank_follow_free.jsonl', 'w', encoding='utf-8') as f1, open(f'{OUT}/bank_follow_trans.jsonl', 'w', encoding='utf-8') as f2:
        for x in B:
            if x['ctx'] == 'free':
                f1.write(json.dumps(keep(x), ensure_ascii=False) + '\n'); n1 += 1
            k = (x['key'][0], int(x['key'][1])); pg = M.get((k[0], k[1] - 1))
            P, G, W = comps(pg), comps(x['gold']), comps(x['wrong'])
            if not (P and G and W) or x['ctx'] in ('none', 'unk'): continue
            sp, sg, sw = skel_many([pg, x['gold'], x['wrong']])
            r = (f'- Follow-up type {x["op"]}. Previous question: {x["prev_q"][-1]}\n'
                 f'  Previous SQL (structure): {sp}\n'
                 f'  Follow-up: {x["q"]}\n'
                 f'  Correct change: {change(P, G)}  ->  {sg}\n'
                 f'  Wrong change: {change(P, W)}  ->  {sw}\n'
                 f'  Lesson: {x["lesson"]}\n')
            y = keep(x); y['render'] = r
            f2.write(json.dumps(y, ensure_ascii=False) + '\n'); n2 += 1
    print(f'F1 与上下文无关 {n1} 条;F2 转移形态 {n2} 条')


if __name__ == '__main__':
    main()
