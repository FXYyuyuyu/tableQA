#!/usr/bin/env python3
"""e316:e286 部署(簇内写法多数,限稳健子簇)的数据集通用副本 —— 与 src/experiments/e286_em_select/deploy.py 逐行相同,
只把对话结构来源(SParC 的 e081 cache.jsonl)换成 CACHE 环境变量(CoSQL 用 e220 cache_cosql.jsonl;CoSQL dev 20 库与 SParC dev 逐字节相同,
sel 的修复 / 判对 / 签名直接可用)。环境变量同原脚本:RUNS、CACHE_TAG、XPRED、OUTPRED、ROUTE_PATH(CoSQL 用空文件 = 无路由)、NO_PRUNE。"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e149_oracle_anatomy'),
                os.path.join(REPO, 'src/experiments/e280_subcluster'), os.path.join(REPO, 'src/experiments/e278_train_testsuite')]
E = os.path.join(REPO, 'src/experiments/e286_em_select')


def emj(a):
    import anatomy as A
    from eval.evaluation import Evaluator
    s1, s2, db = a
    try: return a, bool(Evaluator().eval_exact_match(A.parsed(s1, db), A.parsed(s2, db)))
    except Exception: return a, False


EMPREF = json.load(open(os.path.join(REPO, 'src/experiments/e326_cosql_train_mirror/em_pref_table.json'))) if os.environ.get('EMPREF') == '1' else None


def main():
    import sel as S
    import j5 as SUB
    global _dtype
    sys.path.insert(0, E); from pair_pref import dtype as _dtype
    runs = os.environ['RUNS'].split(',') if os.environ.get('RUNS') else None      # e289:换池(8 个运行名,DROP 槽为占位,随后去掉)
    T = S.prepare('dev', os.environ.get('ROUTE_PATH') or 'src/runs/e140_route_det/traces.jsonl', runs=runs, tag=os.environ.get('CACHE_TAG'))   # e300:换基座时用该基座的路由轨迹
    if os.environ.get('DROP'):
        for t in T: t['cands'] = [c for c in t['cands'] if c['slot'] != int(os.environ['DROP'])]
    R = [json.loads(l) for l in open(os.path.join(REPO, os.environ.get('CACHE', 'src/experiments/e081_contrastive/cache.jsonl')))]   # e316:数据集通用
    if S.UGROUND: S.set_ctx(T)                                                     # e326
    assert [(str(r['dialog_id']), r['turn_id']) for r in R] == [(t['did'], t['tid']) for t in T]
    by = defaultdict(dict)
    for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
    X = os.environ.get('XPRED') or os.path.join(REPO, 'src/experiments/e236_pool_prev_hint/out/pred_e268_X.sql')
    lines = [l.rstrip('\n') for l in open(X, encoding='utf-8')]; it = iter(lines); SUBM = []
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): SUBM.append(next(it))
    plan = []
    for qi, t in enumerate(T):
        info = {}; ch = S.select(t, prune=not os.environ.get('NO_PRUNE'), info=info)   # e312:与部署栈同设
        mem = None
        if 'win' in info:
            cands = [dict(c) for c in t['cands']]
            if t.get('route') and t['route']['sql']: cands[0] = dict(t['route'], slot=0)
            mem = [cands[j] for j in info['groups'][info['win']]]
            if len({m['sql'] for m in mem}) < 2: mem = None
        plan.append((ch, mem))
    jobs = [(qi, T[qi]['db'], sorted({m['sql'] for m in mem}), [c['sql'] for c in T[qi]['cands'] if c['sql']]) for qi, (ch, mem) in enumerate(plan) if mem]
    with ProcessPoolExecutor(20) as ex: SIG = dict(ex.map(SUB.work, jobs, chunksize=2))
    plan = [(ch, [m for m in mem if SIG[qi].get(m['sql']) == SIG[qi].get(ch['sql'])] if mem else None) for qi, (ch, mem) in enumerate(plan)]
    pairs = sorted({(min(a['sql'], b['sql']), max(a['sql'], b['sql']), T[qi]['db']) for qi, (ch, mem) in enumerate(plan) if mem for a in mem for b in mem if a['sql'] != b['sql']})
    with ProcessPoolExecutor(20) as ex: PE = dict(ex.map(emj, pairs, chunksize=16))
    same = lambda a, b, db: a == b or PE.get((min(a, b), max(a, b), db), False)
    out = list(SUBM); fired = mism = 0
    for qi, (ch, mem) in enumerate(plan):
        if not mem or len({m['sql'] for m in mem}) < 2: continue
        db = T[qi]['db']; cls = []
        for m in mem:
            for C in cls:
                if same(C[0]['sql'], m['sql'], db): C.append(m); break
            else: cls.append([m])
        cur = next((C for C in cls if any(x['sql'] == ch['sql'] for x in C)), None)
        best = max(cls, key=lambda C: (len(C), C is cur))
        if cur is not None and len(best) <= len(cur) and EMPREF:      # e326:不比现役所在类小的类里按两 train 合并偏好表破平(阈 0.8 / ≥10)
            for C in cls:
                if C is cur or len(C) < len(cur): continue
                d = _dtype(C[0]['sql'], cur[0]['sql']); st = EMPREF.get(f'{d[0]}|{int(d[1])}') if d else None
                if st and sum(st) >= 10 and st[0] / sum(st) >= 0.8: best = C; break
            else: best = cur
            if best is not cur:
                if SUBM[qi] != ch['sql']: mism += 1; continue
                out[qi] = S.stage2(best, db, ctx=T[qi].get('ctx'))['sql']; fired += 1; continue
        if cur is None or best is cur or len(best) <= len(cur): continue
        if SUBM[qi] != ch['sql']: mism += 1; continue
        out[qi] = S.stage2(best, db, ctx=T[qi].get('ctx'))['sql']; fired += 1
    it = iter(out)
    with open(os.environ.get('OUTPRED') or os.path.join(E, 'pred_e286_X.sql'), 'w', encoding='utf-8') as f:
        for i in range(max(by) + 1):
            if i > 0: f.write('\n')
            for j in sorted(by.get(i, {})): f.write(next(it) + '\n')
    print(f'替换 {fired} 轮;复刻选择与部署栈提交不一致而跳过 {mism} 轮')


if __name__ == '__main__':
    main()
