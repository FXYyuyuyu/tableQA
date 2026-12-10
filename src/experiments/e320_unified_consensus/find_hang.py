#!/usr/bin/env python3
"""e320:找出让官方评测卡死的预测(CoSQL)。只测"新 pred 中未在已完成评测的 pred 里出现过的 (sql, gold, db)"。
每条单独起进程:内存上限 3G(RLIMIT_AS),30 秒后强杀;并发 ≤6,全程同时存活的子进程 ≤6(吸取 safe_eval 拖垮服务器的教训)。
用法:find_hang.py <CACHE> <已完成 pred ...> -- <新 pred ...>  → 打印超时 / 爆内存的条目(轮下标、db、SQL)"""
import json, os, sys, time, resource, multiprocessing as mp
from collections import defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path[:0] = [REPO, 'src', 'src/experiments/e158_calibration_hints']
from mtsql.common import bootstrap_paths; bootstrap_paths()
def child(a, q):
    resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))
    from t2sql.genutil import ex_correct, eval_exec_match
    d = os.environ.get('DBDIR')          # 设了就在该库目录(如 CoSQL 原库)上判 EX,否则测试库 TS
    try: q.put(bool(ex_correct(*a)) if not d else eval_exec_match(db=os.path.join(d, a[2], a[2] + '.sqlite'), p_str=a[0], g_str=a[1], plug_value=False, keep_distinct=False, progress_bar_for_each_datapoint=False) == 1)
    except BaseException as e: q.put(repr(e)[:80])
def load(p, R, by):
    from h1_rule import rewrite as h1b
    it = iter([l.rstrip('\n') for l in open(p, encoding='utf-8')]); out = []
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): out.append(next(it))
    return [h1b(s, r['question'], True) or s for s, r in zip(out, R)]
if __name__ == '__main__':
    R = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8')]; by = defaultdict(dict)
    for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
    k = sys.argv.index('--'); old, new = sys.argv[2:k], sys.argv[k + 1:]
    seen = {(s, i) for p in old for i, s in enumerate(load(p, R, by))}
    todo = sorted({(i, s) for p in new for i, s in enumerate(load(p, R, by)) if (s, i) not in seen})
    print(f'待测 {len(todo)} 条', flush=True); T0 = list(todo)
    ctx = mp.get_context('fork'); run = []; bad = []
    while todo or run:
        while todo and len(run) < 6:
            i, s = todo.pop(); q = ctx.Queue(); pr = ctx.Process(target=child, args=((s, R[i]['gold'], R[i]['db_id']), q)); pr.start(); run.append((pr, q, i, s, time.time()))
        time.sleep(0.2); keep = []
        for pr, q, i, s, t0 in run:
            if not pr.is_alive():
                pr.join(); r = q.get() if not q.empty() else 'NO_RESULT'
                if not isinstance(r, bool): bad.append((i, 'ERR ' + str(r), s))
            elif time.time() - t0 > 30:
                pr.kill(); pr.join(); bad.append((i, 'TIMEOUT', s))
            else: keep.append((pr, q, i, s, t0))
        run = keep
    if os.environ.get('LIST'): [print(f'{i}\t{R[i]["db_id"]}\t{s}') for i, s in sorted(set(T0))]
    for i, why, s in bad: print(f'{i}\t{why}\t{R[i]["db_id"]}\t{s}', flush=True)
    print('完成', len(bad), flush=True)
