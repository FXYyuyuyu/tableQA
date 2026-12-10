#!/usr/bin/env python3
"""e202 J5:新工程基线 T1(e170 池 + A7 换 e007)上,问句不变式 / 执行形态检查的
(a) gold 成立率(触发轮中 gold 不违反的比例);(b) 争议轮改选:胜出组代表违反、票差 ≤g 的组代表不违反 → 改选其中票最多者;
赢 / 输 / 精度 / 库 5 折净。train 用 e193 官方口径标签;dev 用官方 TS(只在 train 过门后跑,带 --rules 指定)。
用法:python j5.py train   |   python j5.py dev <规则,...> <g>"""
import json, os, random, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e187_answer_type', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band',
                'src/experiments/e147_train_mirror', 'src/experiments/e184_sync_gate', 'src/experiments/e202_post_checks']
from upper import load
from ask import items
from transform_probe import run, canon
import anatomy as A
import checks as C

GATE = 71.0


def build(split):
    keys, OK, SIG, FORM, META, SQ, pool = load(split)
    if split == 'train':
        ND = json.load(open('src/experiments/e193_baserate/nd_labels_train.json'))
        lab0 = lambda n, k: ND[f'{n}|{k[0]}|{k[1]}']
        a7 = 'e179_opfirst_a7'
        for l in open(f'src/runs/{a7}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); k = (str(t['dialog_id']), int(t['turn_id']))
            if k in META: SQ[('A7', k)] = (t['pred_sql'] or '').strip()
        lab = lambda n, k: ND[f'{a7}|{k[0]}|{k[1]}'] if n == 'A7' else lab0(n, k)
    else:
        CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
        R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
        t_of = {(str(r['dialog_id']), r['turn_id']): t for t, r in enumerate(R)}
        for k in keys: SQ[('A7', k)] = CH['e179d_opfirst_a7']['sql'].get(str(t_of[k]), '') or ''
        lab = lambda n, k: bool(CH['e179d_opfirst_a7']['ts'].get(str(t_of[k]), False)) if n == 'A7' else OK[(n, k)]
    P = ['A7' if n == 'e007' else n for n in pool]
    jobs = sorted({(SQ[(n, k)], META[k]['db']) for n in P for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=24) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    for k in keys:
        SIG[('A7', k)] = canon(RAW[(SQ[('A7', k)], META[k]['db'])]) if RAW[(SQ[('A7', k)], META[k]['db'])] is not None else None
        FORM[('A7', k)] = float(A.E.SIGN @ A.E.form(SQ[('A7', k)]))
    Q = {k: q for k, prev, q in items(split)}
    return dict(keys=keys, SIG=SIG, FORM=FORM, META=META, SQ=SQ, P=P, lab=lab, RAW=RAW, Q=Q)


def checks_of(d, n_or_sql, k, is_gold=False):
    sql = d['META'][k]['gold'] if is_gold else d['SQ'][(n_or_sql, k)]
    return set(C.violations(d['Q'][k], sql)) | set(C.shape_violations(d['Q'][k], d['RAW'][(sql, d['META'][k]['db'])]))


RULES = ['count', 'each', 'order', 'topk', 'entity', '问名字全是数字', '问数量返回多行', '空']


def override(d, ks, rules, g):
    P = d['P']; w = l = fire = 0; ch = {}
    for k in ks:
        gr = defaultdict(list)
        for n in P:
            if d['SIG'][(n, k)] is not None: gr[d['SIG'][(n, k)]].append(n)
        if len(gr) < 2: continue
        o = sorted(gr, key=lambda s: (-len(gr[s]), min(P.index(n) for n in gr[s])))
        rep = lambda s: max(gr[s], key=lambda n: (d['FORM'][(n, k)], -P.index(n)))
        win = o[0]; vw = checks_of(d, rep(win), k) & set(rules)
        if not vw: continue
        alts = [s for s in o[1:] if len(gr[win]) - len(gr[s]) <= g and not (checks_of(d, rep(s), k) & set(rules))]
        if not alts: continue
        fire += 1; a, b = d['lab'](rep(win), k), d['lab'](rep(alts[0]), k)
        w += b and not a; l += a and not b; ch[k] = (b and not a) - (a and not b)
    return w, l, fire, ch


def main():
    split = sys.argv[1]; d = build(split); keys = d['keys']
    dbs = sorted({d['META'][k]['db'] for k in keys}); rng = random.Random(0); rng.shuffle(dbs); fold = {db: i % 5 for i, db in enumerate(dbs)}
    if split == 'train':
        print('## (a) 规则触发轮数、gold 违反(= 规则在 gold 上不成立)、池内候选违反')
        import re as _re
        qn = lambda k: ' ' + _re.sub(r'\s+', ' ', d['Q'][k].lower()) + ' '
        TRIG = {'count': lambda k: C.q_count(qn(k)), 'each': lambda k: C.q_each(qn(k)), 'order': lambda k: C.q_order(qn(k)),
                'topk': lambda k: C.q_topk(qn(k)) is not None, 'entity': lambda k: C.q_entity(qn(k).strip()) is not None,
                '问名字全是数字': lambda k: bool(_re.search(r'\bnames?\b', qn(k))), '问数量返回多行': lambda k: bool(_re.search(r'\bhow many\b', qn(k))),
                '空': lambda k: True}
        for r in RULES:
            tk = [k for k in keys if TRIG[r](k)]
            gv = sum(r in checks_of(d, None, k, True) for k in tk)
            pv = sum(r in checks_of(d, n, k) for n in d['P'] for k in tk)
            print(f'   {r:<10} 触发 {len(tk):>4} 轮;gold 违反 {gv:>3}(规则成立 {100*(1-gv/max(len(tk),1)):.1f}%);池内候选违反 {pv:>4} 条·轮')
        print('## (b) 争议轮改选(胜出违反 → 票差 ≤g 内不违反的最高票组)')
        for rules in [[r] for r in RULES] + [['count', 'each', 'order', 'topk'], ['count', 'each', 'order', 'topk', 'entity'],
                                              ['问名字全是数字', '问数量返回多行'], ['count', 'each', 'order', 'topk', '问名字全是数字', '问数量返回多行']]:
            for g in (1, 2, 8):
                w, l, f, ch = override(d, keys, rules, g)
                fn = [0] * 5
                for k, v in ch.items(): fn[fold[d['META'][k]['db']]] += v
                flag = '过门' if w + l and 100 * w / (w + l) >= GATE and w - l >= 3 and min(fn) >= 0 else ''
                print(f'   {"+".join(rules):<44} 票差≤{g}:开火 {f:>3} 改对 {w:>3} / 改错 {l:>3} 精度 {100*w/max(w+l,1):>3.0f}% 折 {fn} {flag}')
    else:
        rules = sys.argv[2].split(','); g = int(sys.argv[3])
        w, l, f, ch = override(d, keys, rules, g)
        print(f'dev {"+".join(rules)} 票差≤{g}:开火 {f} 改对 {w} / 改错 {l}')


if __name__ == '__main__':
    main()
