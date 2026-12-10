#!/usr/bin/env python3
"""e179 J5(零 GPU,在 A5 已有输出上):用户提出的删除类形状修正。
D1 删 SELECT 中只用于 ORDER BY 的非聚合列:该列也在 ORDER BY,SELECT ≥2 项,问句未提到该列名(列名按 _ 拆词,≥3 字母)。
D2 删多余 DISTINCT:单表且 SELECT 含该表主键。(官方评测 keep_distinct=False 会剥掉双方的 DISTINCT ⇒ 预期对分数无影响,实测核对)
D3 删 WHERE 恒真条件(字面量 = 同一字面量)。
另:D1 在 train 全量 gold(镜像外)上的一致性——结构条件成立时 gold 保留该列的比例(=规则会伤 gold 风格的比例);
    集合差的写法:train gold 中 EXCEPT 与 NOT IN 的比例,A5 的使用比例(判断"拆 EXCEPT"是否有确定方向)。"""
import json, os, re, sqlite3, sys
import numpy as np
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e147_train_mirror', 'src/experiments/e163_first_error']
import anatomy as A
from repair_mirror import rep
from transform_probe import canon, run
from first_error import ts
import sqlglot
from sqlglot import exp
from mtsql.data.loader import load_dialogues

TOK = re.compile(r'[a-z]+')


def P(s):
    try:
        t = sqlglot.parse_one(s, read='sqlite')
        return t if isinstance(t, exp.Select) else None
    except Exception: return None


def mentioned(col, q):
    ws = set(TOK.findall(q.lower()))
    parts = [p for p in re.split(r'[_\s]+', col.lower()) if len(p) >= 3]
    return any(p in ws or p.rstrip('s') in ws or p + 's' in ws for p in parts)


def d1_cond(t, q):
    """返回可删的 SELECT 项下标列表(结构条件 + 问句未提到)。"""
    if t is None or not t.args.get('order') or len(t.expressions) < 2: return []
    ocols = {o.this.name.lower() for o in t.args['order'].expressions if isinstance(o.this, exp.Column)}
    idx = [i for i, e in enumerate(t.expressions)
           if isinstance(e, exp.Column) and e.name.lower() in ocols and not mentioned(e.name, q)]
    return idx if len(idx) < len(t.expressions) else []


def d1(sql, q):
    t = P(sql); idx = d1_cond(t, q)
    if not idx: return None
    t.set('expressions', [e for i, e in enumerate(t.expressions) if i not in idx])
    return t.sql(dialect='sqlite')


_PK = {}
def pks(db, table):
    key = (db, table.lower())
    if key not in _PK:
        try:
            c = sqlite3.connect(os.path.join(A.DD, 'database', db, db + '.sqlite'))
            _PK[key] = {r[1].lower() for r in c.execute(f'PRAGMA table_info("{table}")') if r[5]}
            c.close()
        except Exception: _PK[key] = set()
    return _PK[key]


def d2(sql, db):
    t = P(sql)
    if t is None or not t.args.get('distinct'): return None
    tabs = list(t.find_all(exp.Table))
    if len(tabs) != 1: return None
    pk = pks(db, tabs[0].name)
    if not pk or not any(isinstance(e, exp.Column) and e.name.lower() in pk for e in t.expressions): return None
    t.set('distinct', None)
    return t.sql(dialect='sqlite')


def d3(sql):
    t = P(sql)
    if t is None or t.args.get('where') is None: return None
    x = t.args['where'].this
    cs = list(x.flatten()) if isinstance(x, exp.And) else [x]
    keep = [c for c in cs if not (isinstance(c, exp.EQ) and isinstance(c.this, exp.Literal) and isinstance(c.expression, exp.Literal)
                                  and c.this.sql() == c.expression.sql())]
    if len(keep) == len(cs): return None
    if not keep: t.set('where', None)
    else:
        cond = keep[0]
        for c in keep[1:]: cond = exp.and_(cond, c)
        t.set('where', exp.Where(this=cond))
    return t.sql(dialect='sqlite')


def setdiff_kind(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    if t is None: return None
    if isinstance(t, exp.Except) or t.find(exp.Except): return 'EXCEPT'
    if any(isinstance(n.this, exp.In) and n.this.args.get('query') is not None for n in t.find_all(exp.Not)): return 'NOT IN'
    return None


def gold_stats():
    D = load_dialogues('sparc', 'train'); mirror = set(json.load(open('src/experiments/e147_train_mirror/mirror_ids.json')))
    keep = drop = 0; sd = Counter()
    for i, d in enumerate(D):
        if i in mirror: continue
        for tr in d['interaction']:
            t = P(tr['query'])
            if t is not None and t.args.get('order'):
                sel = {e.name.lower() for e in t.expressions if isinstance(e, exp.Column)}
                for o in t.args['order'].expressions:
                    if isinstance(o.this, exp.Column) and not mentioned(o.this.name, tr['utterance']):
                        if o.this.name.lower() in sel:
                            if len(t.expressions) >= 2: keep += 1
                        else: drop += 1
            sd[setdiff_kind(tr['query'])] += 1
    print(f'D1 基率(train gold 镜像外,排序列未在问句中提到):gold 把它放进 SELECT {keep} 次 / 不放 {drop} 次(保留率 {100*keep/max(keep+drop,1):.0f}%)')
    print(f'集合差写法(train gold 镜像外):EXCEPT {sd["EXCEPT"]} / NOT IN {sd["NOT IN"]}')


def load(split):
    if split == 'train':
        keys, META, _, _ = A.load('train')
        d = {}
        for l in open('src/runs/e178_opfirst_a5/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); d[(str(t['dialog_id']), int(t['turn_id']))] = t
        with ProcessPoolExecutor(max_workers=16) as ex:
            S = dict(ex.map(rep, [(k, (d[k]['pred_sql'] or '').strip(), META[k]['db']) for k in keys], chunksize=32))
        mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json')); D = load_dialogues('sparc', 'train')
        Q = {k: D[mids[int(k[0])]]['interaction'][k[1]]['utterance'] for k in keys}
    else:
        keys, META, _, _ = A.load('dev')
        CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
        R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
        t_of = {(str(r['dialog_id']), r['turn_id']): t for t, r in enumerate(R)}
        S = {k: CH['e178d_opfirst_a5']['sql'].get(str(t_of[k]), '') or '' for k in keys}
        Q = {(str(r['dialog_id']), r['turn_id']): r['question'] for r in R}
    return keys, META, S, Q


def judge(split, META, pairs):
    """pairs: {k: (旧 sql, 新 sql)} → {k: (旧对?, 新对?)}"""
    ks = list(pairs)
    if split == 'dev':
        with ProcessPoolExecutor(max_workers=16) as ex:
            a = list(ex.map(ts, [(pairs[k][0], META[k]['gold'], META[k]['db']) for k in ks], chunksize=4))
            b = list(ex.map(ts, [(pairs[k][1], META[k]['gold'], META[k]['db']) for k in ks], chunksize=4))
        return {k: (x, y) for k, x, y in zip(ks, a, b)}
    jobs = sorted({(s, META[k]['db']) for k in ks for s in pairs[k]} | {(META[k]['gold'], META[k]['db']) for k in ks})
    with ProcessPoolExecutor(max_workers=16) as ex: RAW = dict(ex.map(run, jobs, chunksize=8))
    def ok(s, k):
        g = RAW[(META[k]['gold'], META[k]['db'])]; r = RAW.get((s, META[k]['db']))
        if r is None or g is None or canon(r) != canon(g): return False
        return canon(r, True) == canon(g, True) if 'order by' in META[k]['gold'].lower() else True
    return {k: (ok(pairs[k][0], k), ok(pairs[k][1], k)) for k in ks}


def main():
    gold_stats()
    for split in ('train', 'dev'):
        keys, META, S, Q = load(split)
        print(f'\n## {split}(A5 输出)')
        for name, f in (('D1 删只用于排序的非聚合列', lambda k: d1(S[k], Q[k])), ('D2 删含主键的 DISTINCT', lambda k: d2(S[k], META[k]['db'])),
                        ('D3 删恒真条件', lambda k: d3(S[k]))):
            pairs = {}
            for k in keys:
                try: n = f(k)
                except Exception: n = None
                if n and n != S[k]: pairs[k] = (S[k], n)
            res = judge(split, META, pairs) if pairs else {}
            fix = sum(b and not a for a, b in res.values()); brk = sum(a and not b for a, b in res.values())
            fu = sum(1 for k in pairs if k[1] == 0)
            print(f'  {name:<18} 开火 {len(pairs):>3}(首轮 {fu}):改对 {fix} / 改坏 {brk}')
            for k in list(pairs)[:3]:
                print(f'     例 Q: {Q[k][:70]} | {pairs[k][0][:90]} → {pairs[k][1][:90]} | {res[k]}')
        sd = Counter(setdiff_kind(S[k]) for k in keys)
        print(f'  A5 集合差写法:EXCEPT {sd["EXCEPT"]} / NOT IN {sd["NOT IN"]}')


if __name__ == '__main__':
    main()
