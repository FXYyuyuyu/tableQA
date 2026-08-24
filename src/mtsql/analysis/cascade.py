"""Per-run cascade gauge (PROTOCOL: reported for every run).

cascade ratio = P(turn wrong | prev turn wrong) / P(turn wrong | prev turn right), on TS labels.
Reference points: CoE raw-CoT history ~2.4-2.75; structured response-history ~1.5 (Qwen).
e008b's mechanism claim requires: IM up while ratio stays <= ~1.8 (commitment without cascade).

Usage: PYTHONPATH=src:. python -m mtsql.analysis.cascade src/runs/<run>/
"""
import json
import os
import sys
from collections import defaultdict

from mtsql.common import REPO_ROOT, bootstrap_paths

CACHE = os.path.join(REPO_ROOT, 'log', 'sparc', 'h2_ts_cache.json')


def ts_ok(pred, gold, db, cache):
    key = f'{db}|{gold}|{pred}'
    if key in cache:
        return cache[key]
    bootstrap_paths()
    from eval.exec_eval import eval_exec_match
    p = os.path.join(REPO_ROOT, 'data', 'sparc', 'database-testsuite', db, db + '.sqlite')
    try:
        r = eval_exec_match(db=p, p_str=pred, g_str=gold, plug_value=False,
                            keep_distinct=False, progress_bar_for_each_datapoint=False) == 1
    except Exception:
        r = False
    cache[key] = r
    return r


def gauge(run_dir):
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    dlg = defaultdict(dict)
    with open(os.path.join(run_dir, 'traces.jsonl'), encoding='utf-8') as f:
        for line in f:
            t = json.loads(line)
            dlg[int(t['dialog_id'])][t['turn_id']] = t
    n_aw = w_aw = n_ar = w_ar = 0
    stats = {'turns': 0, 'inherit': 0, 'assembled': 0, 'diverged': 0, 'fallback': 0}
    for i in sorted(dlg):
        prev_ok = None
        for j in sorted(dlg[i]):
            t = dlg[i][j]
            ok = ts_ok(t['pred_sql'], t['gold'], t['db_id'], cache)
            stats['turns'] += 1
            if t.get('decision') == 'inherit':
                stats['inherit'] += 1
                if t.get('assembled'):
                    stats['assembled'] += 1
                    stats['diverged'] += bool(t.get('diverged'))
                else:
                    stats['fallback'] += 1
            if prev_ok is not None:
                if prev_ok:
                    n_ar += 1; w_ar += (not ok)
                else:
                    n_aw += 1; w_aw += (not ok)
            prev_ok = ok
    json.dump(cache, open(CACHE, 'w'))
    p_ww = w_aw / max(n_aw, 1)
    p_wr = w_ar / max(n_ar, 1)
    ratio = p_ww / max(p_wr, 1e-9)
    print(f'[cascade] P(wrong|prev wrong) {w_aw}/{n_aw} = {100*p_ww:.0f}%   '
          f'P(wrong|prev right) {w_ar}/{n_ar} = {100*p_wr:.0f}%   ratio {ratio:.2f}')
    if stats['inherit']:
        print(f"[binding] inherit {stats['inherit']}/{stats['turns']} turns; "
              f"assembled {stats['assembled']} (fallback {stats['fallback']}); "
              f"model-vs-assembler diverged {stats['diverged']}")
    return ratio, stats


if __name__ == '__main__':
    gauge(sys.argv[1])
