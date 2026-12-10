"""e289 执行核对(以本库为依据):对本轮初稿 SQL 做确定性核对,开火时生成给模型看的核对报告(结果行数 / 列 / 前几行 + 标出的问题)。
核对项:执行报错、结果为空、计数问句多行或非数值、单数问句多行、字符串字面值在所比较列中不存在(给出相近的库存值)、连接进来的表其列未被用到。"""
import difflib, os, re, sqlite3, time
import sqlglot
from sqlglot import exp


def _run(path, sql, n=1001):
    try:
        con = sqlite3.connect(f'file:{path}?mode=ro', uri=True); con.text_factory = lambda b: b.decode(errors='ignore')
        t0 = time.time(); con.set_progress_handler(lambda: 1 if time.time() - t0 > 5 else 0, 10000)
        cur = con.execute(sql); rows = cur.fetchmany(n); cols = [d[0] for d in cur.description or []]; con.close(); return rows, cols, None
    except Exception as e: return None, None, str(e)[:160]


def _cols_of(path):
    con = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    T = {}
    for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        T[t.lower()] = [r[1].lower() for r in con.execute(f'PRAGMA table_info("{t}")').fetchall()]
    con.close(); return T


def report(sql, question, db_path):
    """返回 (标出的问题列表, 报告文本);无问题时列表为空。"""
    rows, cols, err = _run(db_path, sql or '')
    issues = []
    if rows is None:
        issues.append(f'The query failed to execute: {err}')
        return issues, 'Execution check of your SQL on the database:\n- ' + issues[0]
    q = ' ' + (question or '').lower() + ' '
    if not rows: issues.append('The result is empty.')
    if re.search(r'\b(how many|number of|count)\b', q) and (len(rows) > 1 or (rows and not all(isinstance(v, (int, float)) for v in rows[0]))):
        issues.append(f'The question asks for a count, but the query returns {len(rows)} row(s) with columns {cols}.')
    if re.search(r'^\s*(which one|what is the|who is the|which .{0,30} has the (most|least|highest|lowest))', (question or '').lower()) and len(rows) > 1:
        issues.append(f'The question asks for a single item, but the query returns {len(rows) if len(rows) <= 1000 else "more than 1000"} rows.')
    try: ast = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: ast = None
    fmt_only = False                                                                # e289v:有字面值只在忽略大小写 / 首尾空格时才命中
    if ast is not None:
        tcols = _cols_of(db_path)
        for s in ast.find_all(exp.Select):
            al = {(t.alias_or_name or t.name).lower(): t.name.lower() for t in s.find_all(exp.Table)}
            for cmp in list(s.find_all(exp.EQ)) + list(s.find_all(exp.Like)):
                l, r = cmp.left, cmp.right
                if isinstance(r, exp.Column) and isinstance(l, exp.Literal): l, r = r, l
                if not (isinstance(l, exp.Column) and isinstance(r, exp.Literal) and r.is_string): continue
                tn = al.get((l.table or '').lower()) or next((t for t in set(al.values()) if l.name.lower() in tcols.get(t, [])), None)
                if not tn: continue
                op = 'LIKE' if isinstance(cmp, exp.Like) else '='
                hit, _, _ = _run(db_path, f'SELECT 1 FROM "{tn}" WHERE "{l.name}" {op} \'{r.this.replace(chr(39), chr(39) * 2)}\' LIMIT 1', 2)
                if hit == []:
                    lit = r.this.replace(chr(39), chr(39) * 2)                      # e289v:只差大小写 / 首尾空格时不算"值不存在"(库存值格式怪癖,如 flight_2 的首尾空格)
                    fmt, _, _ = _run(db_path, f'SELECT 1 FROM "{tn}" WHERE LOWER(TRIM("{l.name}")) {op} LOWER(TRIM(\'{lit}\')) LIMIT 1', 2)
                    if fmt: fmt_only = True; continue
                    vals, _, _ = _run(db_path, f'SELECT DISTINCT "{l.name}" FROM "{tn}" LIMIT 2000', 2001)
                    sv = [str(v[0]) for v in (vals or []) if v[0] is not None]               # e289v:相近值按库存原样给出(原先误转小写)
                    lo = difflib.get_close_matches(r.this.strip('%').lower(), [x.lower() for x in sv], n=3, cutoff=0.5)
                    near = [next(x for x in sv if x.lower() == y) for y in lo]
                    issues.append(f'The value \'{r.this}\' does not occur in column {tn}.{l.name}' + (f'; similar stored values: {near}.' if near else '.'))
            for jn in (s.args.get('joins') or []):
                tb = jn.this
                if not isinstance(tb, exp.Table): continue
                alias = (tb.alias_or_name or tb.name).lower(); tn = tb.name.lower()
                used = any(((c.table or '').lower() == alias or (not c.table and c.name.lower() in tcols.get(tn, []))) and c.find_ancestor(exp.Join) is not jn
                           for c in s.find_all(exp.Column) if c.find_ancestor(exp.Select) is s)
                if not used: issues.append(f'Table {tb.name} is joined but none of its columns is used; an inner join with it may drop rows.')
    if fmt_only and not rows: issues = [x for x in issues if x != 'The result is empty.']   # e289v:空结果由库存值格式解释,不算问题
    if not issues: return [], ''
    head = f'- Result: {len(rows) if len(rows) <= 1000 else "more than 1000"} row(s); columns: {cols}' + (f'; first rows: {[tuple(r) for r in rows[:3]]}' if rows else '')
    return issues, 'Execution check of your SQL on the database:\n' + head + '\n' + '\n'.join('- ' + x for x in issues)


INSTR = ('\nIf an issue above means your query does not answer the question, write corrected labelled lines (same format as before, '
         'ending with the SQL line). If your query is right despite the check, repeat your previous answer unchanged.')
