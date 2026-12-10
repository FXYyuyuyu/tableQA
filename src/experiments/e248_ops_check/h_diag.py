#!/usr/bin/env python3
"""e248 用户思路 1 的诊断:e224-H(追问提示加本链上一轮 SQL 的执行结果:行数、列名、前 3 行)为何 dev −10。
对比 H 运行与同配置不加预览的运行(dev: e215d_e055fp_lessonfirst;train: e216_e055fp_firstA),只看追问轮且历史相同的轮
(上一轮 SQL 两边一致,排除级联),按 (a) 上一轮结果形态(0 行 / 1 行 / 2–3 行 / 4–1000 行 / >1000 行 / 报错)、
(b) H 相对原答案改了哪些成分(AST 差分)、(c) H 是否抄用了预览里出现、问句里没有的取值,统计 改对 / 改错。用法:h_diag.py dev|train"""
import json, os, re, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e248_ops_check', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy',
                'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths, db_path; bootstrap_paths()
from mtsql.execution import executor
import opdiff as O

SPLIT = sys.argv[1]
A, B = {'dev': ('e215d_e055fp_lessonfirst', 'e224d_H'), 'train': ('e216_e055fp_firstA', 'e224_H')}[SPLIT]


def judge(a):
    s, g, db = a
    if SPLIT == 'dev':
        from first_error import ts
        return bool(ts((s, g, db)))
    import nodistinct as N
    from transform_probe import canon
    p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)


def shape(a):
    sql, db = a
    r = executor.run(sql or '', db_path('sparc', db))
    if r.status != 'ok': return ('报错', [])
    n = len(r.rows or [])
    tag = '0 行' if n == 0 else '1 行' if n == 1 else '2–3 行' if n <= 3 else '4–1000 行' if n <= 1000 else '>1000 行'
    return (tag, [str(v).lower() for row in (r.rows or [])[:3] for v in row])


def main():
    TA = {(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{A}/traces.jsonl'))}
    TB = {(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{B}/traces.jsonl'))}
    keys = [k for k in TA if k[1] > 0 and k in TB and (k[0], k[1] - 1) in TB and
            (TA[(k[0], k[1] - 1)]['pred_sql'] or '') == (TB[(k[0], k[1] - 1)]['pred_sql'] or '')]
    allf = [k for k in TA if k[1] > 0 and k in TB]
    jobs = [(TA[k]['pred_sql'] or '', TA[k]['gold'], TA[k]['db_id']) for k in allf] + [(TB[k]['pred_sql'] or '', TB[k]['gold'], TB[k]['db_id']) for k in allf]
    with ProcessPoolExecutor(16) as ex:
        R = list(ex.map(judge, jobs, chunksize=8))
        SH = dict(zip(keys, ex.map(shape, [(TB[(k[0], k[1] - 1)]['pred_sql'], TB[k]['db_id']) for k in keys], chunksize=8)))
    oa = dict(zip(allf, R[:len(allf)])); ob = dict(zip(allf, R[len(allf):]))
    w = sum(ob[k] and not oa[k] for k in allf); l = sum(oa[k] and not ob[k] for k in allf)
    print(f'== {SPLIT}  {B} vs {A}:全部追问 {len(allf)} 轮 改对/改错 {w}/{l};其中上一轮 SQL 相同(无级联差){len(keys)} 轮')
    st = Counter()
    for k in keys:
        tag, vals = SH[k]; a, b = TA[k]['pred_sql'] or '', TB[k]['pred_sql'] or ''
        if a == b: st[tag, '不变'] += 1; st[tag, 'n'] += 1; continue
        st[tag, 'n'] += 1; st[tag, '变'] += 1; st[tag, '对'] += ob[k] and not oa[k]; st[tag, '错'] += oa[k] and not ob[k]
        L = O.diff(O.comp(a), O.comp(b)) or {'解析失败'}
        for x in L: st['成分', x, '变'] += 1; st['成分', x, '对'] += ob[k] and not oa[k]; st['成分', x, '错'] += oa[k] and not ob[k]
        q = TB[k]['question'].lower(); hist = ' '.join(TB[(k[0], j)]['question'].lower() for j in range(k[1]))
        newl = {v for v in re.findall(r"'([^']{2,})'", b.replace('"', "'").lower())} - {v for v in re.findall(r"'([^']{2,})'", a.replace('"', "'").lower())}
        copied = any(v in vals and v not in q and v not in hist for v in newl)
        g = '抄用预览取值' if copied else '未抄用'
        st[g, '变'] += 1; st[g, '对'] += ob[k] and not oa[k]; st[g, '错'] += oa[k] and not ob[k]
    print('   上一轮结果形态:轮数 / 答案改变 / 改对 / 改错')
    for tag in ('0 行', '1 行', '2–3 行', '4–1000 行', '>1000 行', '报错'):
        print(f'     {tag:<8} {st[tag, "n"]:>4}  变 {st[tag, "变"]:>3}  对 {st[tag, "对"]:>3}  错 {st[tag, "错"]:>3}')
    print('   H 相对原答案改动的成分(可多个):改变 / 改对 / 改错')
    for x in sorted({k[1] for k in st if k[0] == '成分'}, key=lambda x: -st['成分', x, '变']):
        print(f'     {x:<8} {st["成分", x, "变"]:>4}  对 {st["成分", x, "对"]:>3}  错 {st["成分", x, "错"]:>3}')
    for g in ('抄用预览取值', '未抄用'): print(f'   {g}:改变 {st[g, "变"]}  对 {st[g, "对"]}  错 {st[g, "错"]}')


if __name__ == '__main__':
    main()
