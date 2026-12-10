#!/usr/bin/env python3
"""e320 安全评测:逐轮 TS(first_error.ts,SParC 扩充测试库)与 EX(原库),每条 60 秒超时(超时记错并计数),
避免官方 result_eq 在多列同值集上的置换枚举卡死。报 QM-TS / IM-TS / QM-EX / IM-EX 与对基线的轮 / 整段赢输。
用法:safe_eval.py <CACHE> <基线 pred> <pred1> [<pred2> ...]"""
import json, os, sys, multiprocessing as mp
from collections import defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path[:0] = [REPO, 'src', 'src/experiments/e163_first_error', 'src/experiments/e158_calibration_hints']
from mtsql.common import bootstrap_paths; bootstrap_paths()
def ts(a):
    from first_error import ts as _ts
    try: return bool(_ts(a))
    except Exception: return False
def ex(a):
    from t2sql.genutil import ex_correct
    try: return bool(ex_correct(*a))
    except Exception: return False
def load(p, R, by):
    from h1_rule import rewrite as h1b
    it = iter([l.rstrip('\n') for l in open(p, encoding='utf-8')]); out = []
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): out.append(next(it))
    return [h1b(s, r['question'], True) or s for s, r in zip(out, R)]
def score(fn, jobs):
    res, to = [], 0
    with mp.Pool(16) as pool:
        hs = [pool.apply_async(fn, (j,)) for j in jobs]
        for h in hs:
            try: res.append(h.get(timeout=60))
            except mp.TimeoutError: res.append(False); to += 1
    return res, to
if __name__ == '__main__':
    R = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8')]; by = defaultdict(dict)
    for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
    did = [int(r['dialog_id']) for r in R]; base = None
    for p in sys.argv[2:]:
        S = load(p, R, by); jobs = [(s, r['gold'], r['db_id']) for s, r in zip(S, R)]
        t, to1 = score(ts, jobs); e, to2 = score(ex, jobs)
        D = defaultdict(list)
        for k, (a, b) in enumerate(zip(t, e)): D[did[k]].append((a, b))
        qt, qe = 100 * sum(t) / len(t), 100 * sum(e) / len(e)
        it_, ie = 100 * sum(all(x for x, _ in v) for v in D.values()) / len(D), 100 * sum(all(y for _, y in v) for v in D.values()) / len(D)
        line = f'{os.path.basename(p):<26} QM-TS {qt:.2f} IM-TS {it_:.2f} QM-EX {qe:.2f} IM-EX {ie:.2f}(超时 {to1}/{to2})'
        if base is None: base = (t, D)
        else:
            w = sum(b and not a for a, b in zip(base[0], t)); l = sum(a and not b for a, b in zip(base[0], t))
            bd = {k: all(x for x, _ in v) for k, v in base[1].items()}; nd = {k: all(x for x, _ in v) for k, v in D.items()}
            line += f' | 对基线 TS 轮 {w}/{l} 段 {sum(nd[k] and not bd[k] for k in nd)}/{sum(bd[k] and not nd[k] for k in nd)}'
        print(line, flush=True)
