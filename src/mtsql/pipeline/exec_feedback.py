"""e188 / e190:上一轮 SQL 的执行反馈(本链自身信号:执行报错 / 结果为空 / 会被 R1R2 修复改动)。
fb_note 返回要加在本轮问句前的反馈段(上一轮 SQL 原文 + 执行结果);无信号时返回 ''。与 e184 sync_run.fb_note 同文案。"""
import os, sys, threading
from mtsql.common import db_path
from mtsql.execution import executor

_FB_HEAD = 'Note on your previous answer - the SQL written for the previous question was:\n{sql}\n'
_FB = {'error': 'Running it on the database failed with this error: {d}\nCorrect it as needed when answering this question.\n\n',
       'empty': ('Running it on the database returned no rows. If the previous question should have an answer, find what is wrong '
                 'in it (for example a value written differently in the database, a wrong join or a wrong condition) and correct it '
                 'when answering this question; if no rows is genuinely the right answer, keep it.\n\n'),
       'repair': ('A check against the database suggests that a join or a value in it does not match the data; a checked version is:\n'
                  '{d}\nUse the checked version if it still answers the previous question.\n\n')}
_REP = {}
_L = threading.Lock()


def self_check(sql, db, dataset):
    """返回 (信号, 细节):('error', 报错信息) / ('empty', '') / ('repair', 修复后 SQL) / ('', '')。"""
    r = executor.run(sql or '', db_path(dataset, db))
    if r.status != 'ok': return 'error', (r.error or '')[:200]
    if not r.rows: return 'empty', ''
    with _L:
        if 'f' not in _REP:
            sys.path.insert(0, 'src/experiments/e022_constraint_audit')
            _sv = sys.argv; sys.argv = ['repair.py']
            from repair import repair_join, repair_value, full_support, train_join_support
            from audit import load_schema
            sys.argv = _sv
            sch = load_schema(dataset)
            _REP.update(f=(repair_join, repair_value, full_support, sch, train_join_support(dataset, sch)), fs={})
        repair_join, repair_value, full_support, sch, tsup = _REP['f']
        if db not in _REP['fs']: _REP['fs'][db] = full_support(db, sch[db], tsup)
    try:
        s1, _, _ = repair_join(sql, sch[db], _REP['fs'][db]); s = s1 or sql
        s2, _, _ = repair_value(s, os.path.join('data', dataset, 'database', db, db + '.sqlite')); s = s2 or s
    except Exception:
        return '', ''
    return ('repair', s) if ' '.join(s.split()).lower() != ' '.join((sql or '').split()).lower() else ('', '')


def fb_note(sql, db, dataset):
    kind, d = self_check(sql, db, dataset)
    return (_FB_HEAD.format(sql=sql) + _FB[kind].format(d=d)) if kind else ''
