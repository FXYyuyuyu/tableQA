#!/usr/bin/env python3
"""e150-B:标注习惯"按组聚合时 gold 不带分组键"——基率、可预测性、池子是否系统性答错、定向去键变体的救回与精度。零 GPU。"""
import json, os, re, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'e149_oracle_anatomy'))
import anatomy as A
from transform_probe import canon, run
import sqlglot
from sqlglot import exp
from mtsql.data.loader import load_dialogues


def top(t): return t if isinstance(t, exp.Select) else t.find(exp.Select)


def key_status(sql):
    """顶层有 GROUP BY 且投影含聚合时:返回 'omit'(投影不含任何分组列)/ 'keep' / None(不适用)。"""
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    s = top(t) if t is not None else None
    if s is None or not s.args.get('group'): return None
    if not any(e.find(exp.AggFunc) for e in s.expressions): return None
    gcols = {c.name.lower() for g in s.args['group'].expressions for c in g.find_all(exp.Column)}
    pcols = {c.name.lower() for e in s.expressions if not e.find(exp.AggFunc) for c in e.find_all(exp.Column)}
    return 'keep' if gcols & pcols else 'omit'


def drop_key(sql):
    """去掉顶层投影中的非聚合列,只留聚合项(gold-free)。"""
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    s = top(t) if t is not None else None
    if s is None or not s.args.get('group'): return None
    aggs = [e for e in s.expressions if e.find(exp.AggFunc)]
    if not aggs or len(aggs) == len(s.expressions): return None
    s.set('expressions', aggs); return t.sql(dialect='sqlite')



def main():
    D = load_dialogues('sparc', 'train')
    st = [key_status(t['query']) for d in D for t in d['interaction']]
    app = [x for x in st if x]
    print(f'train 全部 {len(st)} 轮:gold 顶层"GROUP BY + 聚合"的 {len(app)} 轮,其中**不带分组键** {sum(x=="omit" for x in app)}({100*sum(x=="omit" for x in app)/len(app):.1f}%)')

    keys, META, SQL, _ = A.load('train')
    jobs = {(SQL[(n, k)], META[k]['db']) for n in A.NM for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys}
    VAR = {(n, k): drop_key(SQL[(n, k)]) for n in A.NM for k in keys}
    jobs |= {(v, META[k]['db']) for (n, k), v in VAR.items() if v}
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, sorted(jobs), chunksize=64))
    CAN = {a: canon(r) for a, r in RAW.items()}
    def ok(s, k):
        g = (META[k]['gold'], META[k]['db']); c = CAN.get((s, META[k]['db']))
        if c is None or c != CAN[g]: return False
        return canon(RAW[(s, META[k]['db'])], True) == canon(RAW[g], True) if 'order by' in META[k]['gold'].lower() else True
    N = len(keys)
    gs = {k: key_status(META[k]['gold']) for k in keys}
    pool_ok = {k: any(ok(SQL[(n, k)], k) for n in A.NM) for k in keys}
    om = [k for k in keys if gs[k] == 'omit']; kp = [k for k in keys if gs[k] == 'keep']
    print(f'镜像 {N} 轮:gold 不带键 {len(om)} 轮,池答对 {sum(pool_ok[k] for k in om)}({100*sum(pool_ok[k] for k in om)/max(len(om),1):.0f}%);'
          f'gold 带键 {len(kp)} 轮,池答对 {sum(pool_ok[k] for k in kp)}({100*sum(pool_ok[k] for k in kp)/max(len(kp),1):.0f}%)')
    cand_st = {k: [key_status(SQL[(n, k)]) for n in A.NM] for k in om}
    print(f'  gold 不带键的轮上,8 条候选带键的比例 {100*np.mean([x=="keep" for k in om for x in cand_st[k]]):.0f}%')
    pool_ans = {k: {CAN.get((SQL[(n, k)], META[k]['db'])) for n in A.NM} for k in keys}
    new = new_ok = res = fired = 0
    for k in keys:
        vs = {CAN.get((v, META[k]['db'])): v for n in A.NM for v in [VAR[(n, k)]] if v}
        vs = {c: v for c, v in vs.items() if c is not None and c not in pool_ans[k]}
        if vs: fired += 1
        new += len(vs); o = [ok(v, k) for v in vs.values()]; new_ok += sum(o)
        if any(o) and not pool_ok[k]: res += 1
    print(f'定向去键变体(对池内所有"GROUP BY + 聚合 + 带键"候选):触发 {100*fired/N:.1f}% 轮,新答案 {new},精度 {100*new_ok/max(new,1):.1f}%,'
          f'救回全错 {res} 轮(oracle +{100*res/N:.2f}pp)')


if __name__ == '__main__':
    main()
