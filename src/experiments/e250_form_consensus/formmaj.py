#!/usr/bin/env python3
"""e250 严格等价下的写法共识(只为 EM;不改任何执行结果)。
动机:IM-EM 是距 SOTA 最远的指标(−3.60)。e154 T2(簇内按去别名写法数票)IM-EM +1.40 但 TS −0.08——因为原库同结果的簇里混有语义不同的写法。
本版只在"严格等价"成员间换写法:与提交答案在原库 + 3 个自造区分小库(e154 fuzz_sig,专门构造来区分这组 SQL)上结果全部相同。
规则:等价集合 = {提交答案} ∪ {池内该轮候选中与之严格等价者};按 e154 _norm2(sqlglot 去别名)计票,严格最多的写法胜出(与提交答案写法平票则不动)。
用法:formmaj.py train → 报 EM 改对 / 改错 与执行结果变化(train 池简化多数票为"提交答案");
      formmaj.py dev <in.sql> <out.sql> → 部署预测改写(之后再套 em_rewrite W1–W6)。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e154_ts_hedge', 'src/experiments/e184_sync_gate', 'src/experiments/e149_oracle_anatomy']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR

POOL = {'train': ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit'],
        'dev': [f'e241_{r}' for r in ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7',
                                       'e142_chainrw_bankv2', 'e224d_compedit_fix']]}


def _norm2(sql):
    import re, sqlglot
    from sqlglot import exp
    n1 = lambda s: re.sub(r'\s+', ' ', (s or '').strip().rstrip(';').lower())
    try:
        t = sqlglot.parse_one(sql, read='sqlite'); amap = {}
        for tb in t.find_all(exp.Table):
            if tb.alias: amap[tb.alias.lower()] = tb.name.lower(); tb.set('alias', None)
        for c in t.find_all(exp.Column):
            if c.table and c.table.lower() in amap: c.set('table', exp.to_identifier(amap[c.table.lower()]))
        return n1(t.sql(dialect='sqlite'))
    except Exception:
        return n1(sql)


RANK = [0, 3, 7, 4, 5, 1, 6, 2]   # train EM|结果对:e055fp 83.6 > e170 82.3 > compedit 82.0 > e005 80.4 > opfirst 79.4 > plan2 75.6 > chainrw 73.6 > edit 69.8


def choose(args):
    """args = (提交 SQL, 候选列表, db, 种子) → 新提交 SQL(或原样)。"""
    sub, cands, db, seed = args
    from within import fuzz_sig
    s0 = SR.sig(sub, db, 'sparc')
    if s0 is None: return sub
    same = [c for c in cands if c and SR.sig(c, db, 'sparc') == s0]
    texts = sorted(set(same) | {sub})
    if len({_norm2(x) for x in texts}) < 2: return sub
    fz = dict(zip(texts, fuzz_sig((texts, db, seed))))
    eq = [c for c in same if fz.get(c) == fz.get(sub)]
    if os.environ.get('MODE') == 'rank':                  # e250b:严格等价成员里取 train 上"结果对时 EM 也对"比例最高的链的写法
        if not eq: return sub
        ci = {c: i for i, c in reversed(list(enumerate(cands)))}
        best = min(eq, key=lambda c: RANK.index(ci[c]))
        own = [i for i, c in enumerate(cands) if c == sub]
        if own and RANK.index(min(own, key=RANK.index)) <= RANK.index(ci[best]): return sub
        return best
    votes = Counter(_norm2(c) for c in eq)
    f0 = _norm2(sub)
    if not votes: return sub
    best = max(votes, key=lambda f: (votes[f], f == f0))
    if best == f0 or votes[best] <= votes.get(f0, 0): return sub
    return next(c for c in eq if _norm2(c) == best)


def main():
    split = sys.argv[1]
    T = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))} for r in POOL[split]]
    if split == 'train':
        keys = sorted(T[0], key=lambda k: (int(k[0]), k[1]))
        rows = [json.loads(l) for l in open('src/experiments/e248_ops_check/train_pool_vote.jsonl')]   # 简化多数票 + H1b
        subs = [r['pred_sql'] for r in rows]; dbs = [r['db_id'] for r in rows]; golds = [r['gold'] for r in rows]
    else:
        R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
        by = defaultdict(dict)
        for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
        lines = [l.rstrip('\n') for l in open(sys.argv[2], encoding='utf-8')]; it = iter(lines); subs = []
        for i in range(max(by) + 1):
            if i > 0: next(it)
            for j in sorted(by.get(i, {})): subs.append(next(it))
        keys = [(str(r['dialog_id']), r['turn_id']) for r in R]; dbs = [r['db_id'] for r in R]; golds = [r['gold'] for r in R]
    jobs = [(s, [T[c][k]['pred_sql'] or '' for c in range(8)], db, i) for i, (s, k, db) in enumerate(zip(subs, keys, dbs))]
    with ProcessPoolExecutor(16) as ex: new = list(ex.map(choose, jobs, chunksize=4))
    ch = [i for i in range(len(subs)) if new[i] != subs[i]]
    print(f'{split}:{len(subs)} 轮,换写法 {len(ch)} 轮')
    if split == 'train':
        sys.path.insert(0, 'src/experiments/e149_oracle_anatomy')
        import anatomy as A
        from eval.evaluation import Evaluator
        EV = Evaluator()
        def em(s, g, db):
            try: return bool(EV.eval_exact_match(A.parsed(s, db), A.parsed(g, db)))
            except Exception: return False
        w = sum(em(new[i], golds[i], dbs[i]) and not em(subs[i], golds[i], dbs[i]) for i in ch)
        l = sum(em(subs[i], golds[i], dbs[i]) and not em(new[i], golds[i], dbs[i]) for i in ch)
        sch = sum(SR.sig(new[i], dbs[i], 'sparc') != SR.sig(subs[i], dbs[i], 'sparc') for i in ch)
        print(f'   EM 改对 {w} / 改错 {l};原库执行结果改变 {sch} 轮(应为 0)')
        for i in ch[:6]: print(f'   原:{subs[i]}\n   新:{new[i]}\n   gold:{golds[i]}')
    else:
        it = iter(new)
        with open(sys.argv[3], 'w', encoding='utf-8') as f:
            for i in range(max(by) + 1):
                if i > 0: f.write('\n')
                for j in sorted(by.get(i, {})): f.write(next(it) + '\n')


if __name__ == '__main__':
    main()
