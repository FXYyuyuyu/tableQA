#!/usr/bin/env python3
"""e159-B:单向确定性改写规则挖掘(train 镜像,零 GPU;gold 只用于打分)。

候选规则 = 改写算子 × 问句线索(× 首轮 / 追问)。在 train 镜像 8 条链的全部答案(repaired,1233 轮 × 8)上:
  触发 = 算子可施加且线索成立的答案数;修好 = 原错改后对;改坏 = 原对改后错;精度 = 修好 /(修好+改坏)。
判对 = 原库官方口径(规范形:列置换不变 / 双空相等 / gold 有 ORDER BY 比行序)。
入选门槛(预先定死):净(修好−改坏)≥ 8 且 精度 ≥ 0.75,且线索不是"无条件"之外还需与 H1b 不重复。
入选规则写入 rules.json,供 dev 一次性检验。
"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = ['src/experiments/e149_oracle_anatomy', 'src/experiments/e158_calibration_hints']
import anatomy as A
from transform_probe import canon, run
import sqlglot
from sqlglot import exp
from mtsql.data.loader import load_dialogues

isname = lambda c: bool(re.search(r'name', c, re.I))
isid = lambda c: bool(re.search(r'(^|_)id$|id$', c, re.I))


def P(s):
    try: return sqlglot.parse_one(s, read='sqlite')
    except Exception: return None


def top(t): return t if isinstance(t, exp.Select) else None


def op_drop_orderagg(t):
    s = top(t)
    if s is None or not s.args.get('order'): return None
    oaggs = {a.sql().lower() for o in s.args['order'].expressions for a in o.find_all(exp.AggFunc)}
    oal = {o.this.name.lower() for o in s.args['order'].expressions if isinstance(o.this, exp.Column)}
    keep, drop = [], []
    for e in s.expressions:
        inner = e.this if isinstance(e, exp.Alias) else e
        hit = isinstance(inner, exp.AggFunc) and (inner.sql().lower() in oaggs or (isinstance(e, exp.Alias) and e.alias.lower() in oal))
        (drop if hit else keep).append(e)
    if not drop or not keep or any(x.find(exp.AggFunc) for x in keep): return None
    for e in drop:
        if isinstance(e, exp.Alias):
            for o in s.args['order'].expressions:
                if isinstance(o.this, exp.Column) and o.this.name.lower() == e.alias.lower(): o.set('this', e.this.copy())
    s.set('expressions', keep); return t


def op_drop_groupkey(t):
    s = top(t)
    if s is None or not s.args.get('group'): return None
    aggs = [e for e in s.expressions if e.find(exp.AggFunc)]
    if not aggs or len(aggs) == len(s.expressions): return None
    s.set('expressions', aggs); return t


def op_add_groupkey(t):
    s = top(t)
    if s is None or not s.args.get('group') or not all(e.find(exp.AggFunc) for e in s.expressions): return None
    g = [x.copy() for x in s.args['group'].expressions]
    s.set('expressions', g + list(s.expressions)); return t


def op_star(t):
    s = top(t)
    if s is None or s.args.get('group') or any(e.find(exp.AggFunc) for e in s.expressions) or any(isinstance(e, exp.Star) for e in s.expressions): return None
    s.set('expressions', [exp.Star()]); return t


def op_drop_id(t):
    s = top(t)
    if s is None: return None
    cols = [(e, [c.name for c in e.find_all(exp.Column)]) for e in s.expressions]
    ids = [e for e, cs in cols if cs and not e.find(exp.AggFunc) and all(isid(c) for c in cs)]
    rest = [e for e in s.expressions if e not in ids]
    if not ids or not rest or not any(isname(c) for e in rest for c in [x.name for x in e.find_all(exp.Column)]): return None
    s.set('expressions', rest); return t


def op_countstar(t):
    s = top(t)
    if s is None: return None
    hit = False
    for c in s.find_all(exp.Count):
        if c.this is not None and not isinstance(c.this, exp.Star):
            c.set('this', exp.Star()); hit = True
    return t if hit else None


def op_count_distinct(t):
    """COUNT(*) → COUNT(DISTINCT 投影/分组外的首个主键列)太依赖结构;此处只做 COUNT(col) → COUNT(DISTINCT col)。"""
    s = top(t)
    if s is None: return None
    hit = False
    for c in s.find_all(exp.Count):
        if isinstance(c.this, exp.Column):
            c.set('this', exp.Distinct(expressions=[c.this.copy()])); hit = True
    return t if hit else None


def op_drop_limit(t):
    s = top(t)
    if s is None or not s.args.get('limit'): return None
    s.set('limit', None); return t


OPS = {'删排序专用聚合': op_drop_orderagg, '删分组键': op_drop_groupkey, '补分组键': op_add_groupkey, '改SELECT *': op_star,
       '删id列(留名称)': op_drop_id, 'COUNT(x)→COUNT(*)': op_countstar, 'COUNT(x)→COUNT(DISTINCT x)': op_count_distinct,
       '删LIMIT': op_drop_limit}
CUES = {
    '无条件': lambda q: True,
    '含计数词': lambda q: bool(re.search(r'\b(number|how many|count|total|amount|sum|average|avg)\b', q, re.I)),
    '无计数词': lambda q: not re.search(r'\b(number|numbers|how many|count|counts|total|amount|sum|average|avg|mean)\b', q, re.I),
    '含each/per': lambda q: bool(re.search(r'\b(each|per|every|for all)\b', q, re.I)),
    '无each/per': lambda q: not re.search(r'\b(each|per|every)\b', q, re.I),
    '含names': lambda q: bool(re.search(r'\bnames?\b', q, re.I)),
    '含ids': lambda q: bool(re.search(r'\bids?\b', q, re.I)),
    '无ids': lambda q: not re.search(r'\bids?\b', q, re.I),
    '含信息类词': lambda q: bool(re.search(r'\b(information|info|details?|about|records?|everything|all the data)\b', q, re.I)),
    '含最高级': lambda q: bool(re.search(r'\b(most|least|highest|lowest|largest|smallest|oldest|youngest|greatest|fewest|top|maximum|minimum)\b', q, re.I)),
    '无最高级无数字': lambda q: not re.search(r'\b(most|least|highest|lowest|largest|smallest|oldest|youngest|greatest|fewest|top|maximum|minimum|first|last|one|two|three|\d+)\b', q, re.I),
    '含different/distinct/unique': lambda q: bool(re.search(r'\b(different|distinct|unique)\b', q, re.I)),
}
CUES['最高级或无计数词'] = lambda q: CUES['含最高级'](q) or CUES['无计数词'](q)
CUES['each/per或无最高级无数字'] = lambda q: CUES['含each/per'](q) or CUES['无最高级无数字'](q)


def job(a):
    sql, db = a
    t0 = P(sql); out = {}
    if t0 is None: return a, out
    for name, f in OPS.items():
        try:
            r = f(t0.copy())
            if r is not None: out[name] = r.sql(dialect='sqlite')
        except Exception: pass
    return a, out


def main():
    keys, META, SQL, _ = A.load('train')
    mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json'))
    D = load_dialogues('sparc', 'train')
    Q = {k: D[mids[int(k[0])]]['interaction'][k[1]]['utterance'] for k in keys}
    pairs = sorted({(SQL[(n, k)], META[k]['db']) for n in A.NM for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: RW = dict(ex.map(job, pairs, chunksize=32))
    ejobs = set(pairs) | {(META[k]['gold'], META[k]['db']) for k in keys}
    for (s, db), d in RW.items(): ejobs |= {(v, db) for v in d.values()}
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, sorted(ejobs), chunksize=64))
    CAN = {a: canon(r) for a, r in RAW.items()}

    def ok(s, k):
        g = (META[k]['gold'], META[k]['db']); c = CAN.get((s, META[k]['db']))
        if c is None or c != CAN[g]: return False
        return canon(RAW[(s, META[k]['db'])], True) == canon(RAW[g], True) if 'order by' in META[k]['gold'].lower() else True
    stat = defaultdict(Counter)
    for k in keys:
        q = Q[k]; ph = '首轮' if k[1] == 0 else '追问'
        for n in A.NM:
            s = SQL[(n, k)]; rw = RW.get((s, META[k]['db']), {})
            if not rw: continue
            before = ok(s, k)
            for op, s2 in rw.items():
                after = ok(s2, k)
                for cue, f in CUES.items():
                    if not f(q): continue
                    for phase in ('全部', ph):
                        key = (op, cue, phase); stat[key]['fire'] += 1
                        stat[key]['gain'] += (after and not before); stat[key]['hurt'] += (before and not after)
    rows = []
    for (op, cue, phase), c in stat.items():
        g, h = c['gain'], c['hurt']
        rows.append((g - h, op, cue, phase, c['fire'], g, h, g / max(g + h, 1)))
    rows.sort(reverse=True)
    print(f'{"算子":<24}{"线索":<22}{"阶段":<6}{"触发":>6}{"修好":>6}{"改坏":>6}{"净":>6}{"精度":>7}')
    for net, op, cue, phase, fire, g, h, pr in [r for r in rows if r[2] in ('最高级或无计数词', '含最高级', '无计数词', 'each/per或无最高级无数字', '含each/per', '无最高级无数字')]:
        print(f'{op:<24}{cue:<22}{phase:<6}{fire:>6}{g:>6}{h:>6}{net:>+6}{100*pr:>6.0f}%')
    sel = [dict(op=op, cue=cue, phase=phase, net=net, gain=g, hurt=h, prec=pr)
           for net, op, cue, phase, fire, g, h, pr in rows if net >= 8 and pr >= 0.75]
    # 同一算子只保留净收益最高的一条(避免同一改写被不同线索重复计入)
    best = {}
    for r in sel:
        if r['op'] not in best or r['net'] > best[r['op']]['net']: best[r['op']] = r
    json.dump(list(best.values()), open('src/experiments/e159_rule_mining/rules.json', 'w'), ensure_ascii=False, indent=1)
    print(f'\n入选(净 ≥8 且精度 ≥75%,每算子取净收益最高的一条):')
    for r in best.values(): print(f'  {r}')


if __name__ == '__main__':
    main()
