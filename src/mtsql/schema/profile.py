"""e304 列画像:每列的不同值个数 / 行数(是否唯一)、类别列的全部取值、其余文本列的常见取值、数值列的范围。
取值去掉首尾空格后显示(库存值带首尾空格时 gold 仍写问句原文,见 e289)。只读原库,与问句无关,按库缓存。"""
import os, sqlite3

_CACHE = {}


def _fmt(v, n=25):
    s = str(v).strip()
    return s if len(s) <= n else s[:n] + '…'


def _uniq(vals):
    out = []
    for v in vals:
        if v not in out: out.append(v)
    return out


def column_profile(dataset, db_id, keep_tables=None, max_cat=10, n_common=3):
    key = (dataset, db_id, tuple(sorted(keep_tables)) if keep_tables else None)
    if key in _CACHE:
        return _CACHE[key]
    from mtsql.common import db_path
    con = sqlite3.connect(f'file:{db_path(dataset, db_id)}?mode=ro', uri=True)
    con.text_factory = lambda b: b.decode(errors='ignore')
    lines = []
    for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        if t.lower().startswith('sqlite_') or (keep_tables and t.lower() not in keep_tables):
            continue
        try:
            n = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
        except Exception:
            continue
        if not n:
            lines.append(f'{t} (0 rows)')
            continue
        parts = []
        for _, c, typ, *_ in con.execute(f'PRAGMA table_info("{t}")').fetchall():
            try:
                d = con.execute(f'SELECT COUNT(DISTINCT "{c}") FROM "{t}"').fetchone()[0]
                nul = con.execute(f'SELECT COUNT(*) FROM "{t}" WHERE "{c}" IS NULL').fetchone()[0]
                num = con.execute(f'SELECT COUNT(*) FROM "{t}" WHERE "{c}" IS NOT NULL AND typeof("{c}") NOT IN (\'integer\', \'real\')').fetchone()[0] == 0
                tag = f'{c} {d}/{n}' + (' unique' if d == n and n > 1 else '') + (f', {nul} null' if nul else '')
                if num and d:
                    lo, hi = con.execute(f'SELECT MIN("{c}"), MAX("{c}") FROM "{t}"').fetchone()
                    tag += f', {_fmt(lo)}..{_fmt(hi)}' if d > max_cat else ' {' + ', '.join(_uniq(_fmt(v) for (v,) in con.execute(f'SELECT DISTINCT "{c}" FROM "{t}" WHERE "{c}" IS NOT NULL ORDER BY 1').fetchall())) + '}'
                elif d and d <= max_cat:
                    tag += ' {' + ', '.join(_uniq(_fmt(v) for (v,) in con.execute(f'SELECT DISTINCT "{c}" FROM "{t}" WHERE "{c}" IS NOT NULL ORDER BY 1').fetchall())) + '}'
                elif d:
                    top = con.execute(f'SELECT "{c}", COUNT(*) AS k FROM "{t}" WHERE "{c}" IS NOT NULL GROUP BY "{c}" ORDER BY k DESC, 1 LIMIT {n_common}').fetchall()
                    tag += ', e.g. ' + ', '.join(_uniq(_fmt(v) for v, _ in top))
            except Exception:
                continue
            parts.append(tag)
        lines.append(f'{t} ({n} rows): ' + '; '.join(parts))
    con.close()
    out = ('/*\nColumn profiles (distinct values / rows; all values of columns with few distinct values; '
           'value range of numeric columns; values shown trimmed):\n' + '\n'.join(lines) + '\n*/')
    _CACHE[key] = out
    return out
