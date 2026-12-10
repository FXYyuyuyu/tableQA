#!/usr/bin/env python3
"""e259 用户第 3 点:投影规则的跨库检验(train,按库留一)。规则是固定模板、无拟合参数 ⇒ 留一库 = 逐库看净效应;
保留条件:触发库中净正的库占多数、且总净 ≥ +3。作用对象 = 部署顺序下的池答案(简化多数票 → H1b),判对 = 官方语义(原库)。
 P1 "how many / count / number of"(无 each/per/every/for each/by)且 SELECT = 若干列 + 单个 COUNT ⇒ 只留 COUNT
 P3 问句没提 id 时删 SELECT 中的 id 类列(列名以 id 结尾或为主键,且 SELECT 另有非 id 列)
 P5 窄 SELECT *:问句 = "what/which are (all) (the) X?" 或 "show/list/give (me) (all) (the) X",X(去复数)= 表名,
    SQL 为单表、无 WHERE / 聚合 / 分组 ⇒ SELECT *
 (P2 "Which X has the most Y 只返回 X" = 部署中已有的 H1b + C1)
用法:rules_lodo.py train|dev [首轮|全部]"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e158_calibration_hints', 'src/experiments/e193_baserate',
                'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sqlglot
from sqlglot import exp
import sync_run as SR
from h1_rule import rewrite as h1b

SPLIT = sys.argv[1] if len(sys.argv) > 1 else 'train'
SCOPE = sys.argv[2] if len(sys.argv) > 2 else '首轮'
CH = {'train': ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit'],
      'dev': ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']}[SPLIT]
TAG = {'train': 'e247t5', 'dev': 'e241'}[SPLIT]
TB = {t['db_id']: t for t in json.load(open('data/sparc/tables.json'))}
HOW = re.compile(r'\b(how many|count|number of)\b', re.I)
EACH = re.compile(r'\b(each|per|every|for each|for every|by|respective|respectively|group)\b', re.I)
ENT = re.compile(r"^\s*(?:(?:what|which)\s+(?:are|were|is)\s+(?:all\s+)?(?:of\s+)?(?:the\s+)?|(?:show|list|give|display|return|tell)\s+(?:me\s+|us\s+)?(?:all\s+)?(?:of\s+)?(?:the\s+)?)([a-z_ ]+?)\s*[?.!]*\s*$", re.I)


def sing(w):
    w = w.lower().strip()
    for a, b in (('ies', 'y'), ('ses', 's'), ('s', '')):
        if w.endswith(a) and len(w) > len(a) + 2: return w[: -len(a)] + b
    return w


def norm_t(s): return ' '.join(sing(x) for x in re.split(r'[_\s]+', s.lower()) if x)


def top(sql):
    try: t = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return None
    return t if isinstance(t, exp.Select) else None


def P1(sql, q, db):
    if not HOW.search(q) or EACH.search(q): return None
    t = top(sql)
    if t is None: return None
    ex = list(t.expressions); cnt = [e for e in ex if isinstance(e.this if isinstance(e, exp.Alias) else e, exp.Count)]
    if len(cnt) != 1 or len(ex) < 2 or any((e.this if isinstance(e, exp.Alias) else e).find(exp.AggFunc) for e in ex if e not in cnt): return None
    t.set('expressions', cnt)
    return t.sql(dialect='sqlite')


def P3(sql, q, db):
    if re.search(r'\bids?\b|\bidentif', q, re.I): return None
    t = top(sql)
    if t is None: return None
    tb = TB[db]; pk = {tb['column_names_original'][i][1].lower() for p in tb['primary_keys'] for i in (p if isinstance(p, list) else [p])}
    def isid(e):
        e = e.this if isinstance(e, exp.Alias) else e
        return isinstance(e, exp.Column) and not isinstance(e.this, exp.Star) and (e.name.lower().endswith('id') or e.name.lower() in pk)
    keep = [e for e in t.expressions if not isid(e)]
    if not keep or len(keep) == len(t.expressions) or any(isinstance(e, exp.Star) for e in t.expressions): return None
    t.set('expressions', keep)
    return t.sql(dialect='sqlite')


def P5(sql, q, db):
    m = ENT.match(q or '')
    if not m: return None
    t = top(sql)
    if t is None or t.args.get('where') or t.args.get('group') or t.find(exp.AggFunc) or t.args.get('joins') or t.find(exp.Subquery): return None
    tabs = [x.name for x in t.find_all(exp.Table)]
    if len(tabs) != 1 or norm_t(m.group(1)) != norm_t(tabs[0]): return None
    if any(isinstance(e, exp.Star) for e in t.expressions): return None
    t.set('expressions', [exp.Star()]); t.set('distinct', None)
    return t.sql(dialect='sqlite')


def judge(a):
    s, g, db = a
    if SPLIT == 'dev':
        from first_error import ts
        return bool(ts((s, g, db)))
    import nodistinct as N
    from transform_probe import canon
    p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)


def main():
    T = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{TAG}_{r}/traces.jsonl'))} for r in CH]
    keys = sorted(T[0], key=lambda k: (int(k[0]), k[1]))
    if SCOPE == '首轮': keys = [k for k in keys if k[1] == 0]
    sub = {}
    for k in keys:
        db = T[0][k]['db_id']; grp = defaultdict(list)
        for c in range(8):
            s = SR.sig(T[c][k]['pred_sql'] or '', db, 'sparc')
            if s is not None: grp[s].append(c)
        v = min(grp[max(grp, key=lambda s: (len(grp[s]), -min(grp[s])))]) if grp else 0
        s0 = T[v][k]['pred_sql'] or ''; sub[k] = h1b(s0, T[0][k]['question'], True) or s0
    cand = {}
    for name, f in (('P1 how many 只留计数', P1), ('P3 未问 id 不带 id 列', P3), ('P5 窄 SELECT *', P5)):
        for k in keys:
            s2 = f(sub[k], T[0][k]['question'], T[0][k]['db_id'])
            if s2 and s2 != sub[k]: cand[(name, k)] = s2
    jobs = sorted({(sub[k], T[0][k]['gold'], T[0][k]['db_id']) for k in keys} | {(s, T[0][k]['gold'], T[0][k]['db_id']) for (nm, k), s in cand.items()})
    with ProcessPoolExecutor(16) as ex: R = dict(zip(jobs, ex.map(judge, jobs, chunksize=8)))
    print(f'== {SPLIT} {SCOPE} {len(keys)} 轮(池答案 = 简化多数票 + H1b)')
    for name in ('P1 how many 只留计数', 'P3 未问 id 不带 id 列', 'P5 窄 SELECT *'):
        per = defaultdict(lambda: [0, 0]); fires = 0
        for (nm, k), s2 in cand.items():
            if nm != name: continue
            fires += 1; a = R[(sub[k], T[0][k]['gold'], T[0][k]['db_id'])]; b = R[(s2, T[0][k]['gold'], T[0][k]['db_id'])]
            db = T[0][k]['db_id']; per[db][0] += b and not a; per[db][1] += a and not b
        fx = sum(v[0] for v in per.values()); br = sum(v[1] for v in per.values())
        pos = sum(v[0] > v[1] for v in per.values()); neg = sum(v[0] < v[1] for v in per.values())
        ok = pos > neg and fx - br >= 3
        print(f'   {name:<20} 触发 {fires:>3}  修好/改坏 {fx}/{br}  触发库 {len(per)}:净正 {pos} / 净负 {neg} / 持平 {len(per)-pos-neg}  ⇒ {"保留" if ok else "淘汰"}')


if __name__ == '__main__':
    main()
