"""Shared generation utilities used by both scripts/gen_candidates.py and scripts/run_pipeline.py:
CoE response -> SQL postprocessing, and test-suite EX labeling.
"""
import os
from eval.exec_eval import eval_exec_match

TESTSUITE = os.path.join('data', 'sparc', 'database-testsuite')


def postprocess(resp):
    """Extract the final SQL from a CoE response (mirrors main.postprocess, simplified)."""
    if not resp:
        return ''
    i = resp.find('So SQL')
    if i >= 0:
        resp = resp[i:]
    i = resp.find('SELECT')
    if i < 0:
        i = max(resp.find('select'), 0)
    sql = resp[i:]
    j = sql.find('```')
    if j >= 0:
        sql = sql[:j]
    sql = sql.replace('==', '=').replace('<>', '!=')
    sql = sql.replace('INNER JOIN', 'JOIN').replace('LEFT JOIN', 'JOIN')
    return ' '.join(sql.strip().strip(';').split())


_ex_cache = {}


def ex_correct(sql, gold, db_id):
    """Official test-suite EX (plug_value=False, keep_distinct=False). True if EX-correct.
    Memoized by (db, gold, sql): the K samples of a turn repeat heavily, and test-suite EX (runs
    pred+gold on every test-suite DB) is the run's main CPU cost — dedup it."""
    if not sql:
        return False
    key = (db_id, gold, sql)
    if key in _ex_cache:
        return _ex_cache[key]
    db = os.path.join(TESTSUITE, db_id, db_id + '.sqlite')
    try:
        res = eval_exec_match(db=db, p_str=sql, g_str=gold, plug_value=False,
                              keep_distinct=False, progress_bar_for_each_datapoint=False) == 1
    except Exception:
        res = False
    _ex_cache[key] = res
    return res
