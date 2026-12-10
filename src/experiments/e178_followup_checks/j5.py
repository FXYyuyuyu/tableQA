#!/usr/bin/env python3
"""e178 J5(零 GPU):用户三条思路在 A4 链输出上的作用面与改对/改坏。train 镜像(原库官方口径)+ dev(TS)。
G1 上一轮(本链自己)执行为空/报错时降低继承:这些追问轮的正确率、上一轮已错比例(门控精度)。
G2 子句级继承检查(AST,确定性补丁,不看 gold):
   W  上一轮 WHERE 条件本轮缺失、本轮无同列条件、问句无"拓宽"线索 → AND 补回(表需在本轮 FROM 中);
   G  上一轮有 GROUP BY、本轮无、本轮有聚合、问句含 which/most/least/each/per → 补回分组键;
   J  本轮执行报错且报错为缺列/缺表(缺 JOIN)→ 仅计数。
G3 只用于排序/过滤的聚合进 SELECT:H1b(问句无计数词才删)与无条件删,各自单链改对/改坏、替换 e057 后简化数票赢/输。"""
import json, os, re, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror',
                'src/experiments/e158_calibration_hints', 'src/experiments/e163_first_error', 'src/experiments/e177_a3_followup']
import anatomy as A
import flip_band as F
from repair_mirror import rep
from transform_probe import canon, run
from h1_rule import rewrite as h1
from j5_agg import drop_having_agg
from first_error import ts
import sqlglot
from sqlglot import exp
from mtsql.data.loader import load_dialogues

CMP = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Like, exp.In, exp.Between)
BROADEN = re.compile(r'\b(all|every|instead|regardless|any|other|others|rest|total)\b', re.I)
GROUPQ = re.compile(r'\b(which|most|least|each|per|every|highest|lowest|fewest)\b', re.I)


def P(s):
    try:
        t = sqlglot.parse_one(s, read='sqlite')
        return t if isinstance(t, exp.Select) else None
    except Exception: return None


def aliases(t):
    m = {}
    for x in t.find_all(exp.Table):
        m[(x.alias_or_name or '').lower()] = x.name.lower()
    return m


def conjuncts(w):
    if w is None: return []
    x = w.this
    return list(x.flatten()) if isinstance(x, exp.And) else [x]


def ckey(n):
    return (type(n).__name__, tuple(sorted(c.name.lower() for c in n.find_all(exp.Column))),
            tuple(sorted(str(l.this).lower() for l in n.find_all(exp.Literal))))


def patch_where(prev, cur, q):
    p, c = P(prev), P(cur)
    if p is None or c is None or BROADEN.search(q): return None
    pa, ca = aliases(p), aliases(c)
    inv = {}
    for a, t in ca.items(): inv.setdefault(t, a)
    have = {ckey(n) for n in conjuncts(c.args.get('where'))}
    ccols = {col.name.lower() for n in conjuncts(c.args.get('where')) for col in n.find_all(exp.Column)}
    add = []
    for n in conjuncts(p.args.get('where')):
        if not isinstance(n, CMP) or n.find(exp.Select): continue
        if ckey(n) in have: continue
        cols = list(n.find_all(exp.Column))
        if not cols or any(x.name.lower() in ccols for x in cols): continue
        m = n.copy(); ok = True
        for col in m.find_all(exp.Column):
            qn = (col.table or '').lower()
            if qn:
                tp = pa.get(qn, qn)
                if tp not in inv: ok = False; break
                col.set('table', exp.to_identifier(inv[tp]))
            elif len(set(ca.values())) > 1: ok = False; break
        if ok: add.append(m)
    if not add: return None
    w = c.args.get('where')
    cond = w.this if w is not None else None
    for m in add: cond = m if cond is None else exp.and_(cond, m)
    c.set('where', exp.Where(this=cond))
    return c.sql(dialect='sqlite')


def patch_group(prev, cur, q):
    p, c = P(prev), P(cur)
    if p is None or c is None or not p.args.get('group') or c.args.get('group') or not GROUPQ.search(q): return None
    if not c.find(exp.AggFunc): return None
    pa, ca = aliases(p), aliases(c)
    inv = {}
    for a, t in ca.items(): inv.setdefault(t, a)
    g = p.args['group'].copy()
    for col in g.find_all(exp.Column):
        qn = (col.table or '').lower()
        if qn:
            tp = pa.get(qn, qn)
            if tp not in inv: return None
            col.set('table', exp.to_identifier(inv[tp]))
    c.set('group', g)
    return c.sql(dialect='sqlite')


def h1_uncond(s, q):
    return h1(s, '', False) or drop_having_agg(s)


def load(split):
    if split == 'train':
        F.VARIANTS = {'A4': ('e177_opfirst_a4', 'e057首轮池', None)}
        keys, OK, SIG, FORM = F.load_train()
        _, META, _, _ = A.load('train')
        d = {}
        for l in open('src/runs/e177_opfirst_a4/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); d[(str(t['dialog_id']), int(t['turn_id']))] = t
        with ProcessPoolExecutor(max_workers=16) as ex:
            S = dict(ex.map(rep, [(k, (d[k]['pred_sql'] or '').strip(), META[k]['db']) for k in keys], chunksize=32))
        mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json')); D = load_dialogues('sparc', 'train')
        Q = {k: D[mids[int(k[0])]]['interaction'][k[1]]['utterance'] for k in keys}
    else:
        F.VARIANTS = {'A4': ('x', 'e057首轮池', 'e177d_opfirst_a4')}
        keys, OK, SIG, FORM, _ = F.load_dev()
        _, META, _, _ = A.load('dev')
        CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
        R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
        t_of = {(str(r['dialog_id']), r['turn_id']): t for t, r in enumerate(R)}
        S = {k: CH['e177d_opfirst_a4']['sql'].get(str(t_of[k]), '') or '' for k in keys}
        Q = {(str(r['dialog_id']), r['turn_id']): r['question'] for r in R}
    return keys, OK, SIG, FORM, META, S, Q


def judge(split, META, items):
    """items: {k: sql} → ({k: 对?}, {k: canon 签名})"""
    jobs = sorted({(s, META[k]['db']) for k, s in items.items()} | {(META[k]['gold'], META[k]['db']) for k in items})
    with ProcessPoolExecutor(max_workers=16) as ex: RAW = dict(ex.map(run, jobs, chunksize=8))
    sig = {k: canon(RAW[(s, META[k]['db'])]) for k, s in items.items()}
    if split == 'train':
        def ok(s, k):
            g = RAW[(META[k]['gold'], META[k]['db'])]; r = RAW.get((s, META[k]['db']))
            if r is None or g is None or canon(r) != canon(g): return False
            return canon(r, True) == canon(g, True) if 'order by' in META[k]['gold'].lower() else True
        return {k: ok(s, k) for k, s in items.items()}, sig, RAW
    ks = list(items)
    with ProcessPoolExecutor(max_workers=16) as ex:
        r = dict(zip(ks, ex.map(ts, [(items[k], META[k]['gold'], META[k]['db']) for k in ks], chunksize=4)))
    return r, sig, RAW


def main():
    for split in ('train', 'dev'):
        keys, OK, SIG, FORM, META, S, Q = load(split)
        uk = [k for k in keys if k[1] > 0]
        okA = {k: OK[('A4', k)] for k in keys}
        _, _, RAW = judge(split, META, {k: S[k] for k in keys})
        print(f'\n######## {split}:A4 单链 {100*np.mean(list(okA.values())):.2f},追问 {100*np.mean([okA[k] for k in uk]):.2f}')
        # G1
        g = Counter()
        for k in uk:
            p = (k[0], k[1] - 1); r = RAW.get((S[p], META[p]['db']))
            st = '上一轮报错' if r is None else ('上一轮空结果' if len(r) == 0 else '上一轮有结果')
            g[(st, 'n')] += 1; g[(st, '本轮对')] += okA[k]; g[(st, '上一轮错')] += not okA[p]
        print('## G1 上一轮执行状态(本链自己)')
        for st in ('上一轮报错', '上一轮空结果', '上一轮有结果'):
            n = g[(st, 'n')]
            if n: print(f'  {st:<8} {n:>4} 轮({100*n/len(uk):.1f}%):本轮对 {100*g[(st,"本轮对")]/n:.1f}%,上一轮确实错 {100*g[(st,"上一轮错")]/n:.1f}%')
        # G2 / G3
        rules = {'W 补回上一轮条件': lambda k: patch_where(S[(k[0], k[1] - 1)], S[k], Q[k]) if k[1] > 0 else None,
                 'G 补回分组键': lambda k: patch_group(S[(k[0], k[1] - 1)], S[k], Q[k]) if k[1] > 0 else None,
                 'H1b(无计数词才删)': lambda k: h1(S[k], Q[k], True),
                 '无条件删排序/HAVING 聚合': lambda k: h1_uncond(S[k], Q[k])}
        print('## G2 / G3 确定性补丁(单链改对/改坏;替换 e057 后简化数票赢/输)')
        base = {k: F.vote(A.NM, k, OK, SIG, FORM) for k in keys}
        for name, f in rules.items():
            new = {}
            for k in keys:
                try: s2 = f(k)
                except Exception: s2 = None
                if s2 and s2 != S[k]: new[k] = s2
            okn, sign, _ = judge(split, META, new) if new else ({}, {}, {})
            fix = sum(okn[k] and not okA[k] for k in new); brk = sum(okA[k] and not okn[k] for k in new)
            nm = 'A4·' + name
            for k in keys:
                OK[(nm, k)] = okn.get(k, okA[k]); SIG[(nm, k)] = sign.get(k, SIG[('A4', k)])
                FORM[(nm, k)] = float(A.E.SIGN @ A.E.form(new.get(k, S[k])))
            pool_base = ['A4' if n == 'e057首轮池' else n for n in A.NM]
            pool_new = [nm if n == 'e057首轮池' else n for n in A.NM]
            vb = {k: F.vote(pool_base, k, OK, SIG, FORM) for k in keys}; vn = {k: F.vote(pool_new, k, OK, SIG, FORM) for k in keys}
            fu = sum(1 for k in new if k[1] == 0)
            print(f'  {name:<22} 开火 {len(new):>4}(首轮 {fu}):单链 改对 {fix} / 改坏 {brk};'
                  f'池(A4 替换 e057 为基准)赢 {sum(vn[k] and not vb[k] for k in keys)} / 输 {sum(vb[k] and not vn[k] for k in keys)}')
        # J:执行报错
        errs = [k for k in uk if RAW.get((S[k], META[k]['db'])) is None]
        print(f'## G2-J 追问轮执行报错 {len(errs)} 轮(缺 JOIN 等会落在这里)')


if __name__ == '__main__':
    main()
