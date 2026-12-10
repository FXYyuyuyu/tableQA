"""在独立解释器(带 pandas 的环境)里执行参照解代码:argv[1] = sqlite 路径,stdin = 代码;stdout = JSON {status, rows}。"""
import json, math, sqlite3, sys
import pandas as pd, numpy as np


def js(v):
    if isinstance(v, np.generic): v = v.item()
    if v is None: return None
    if isinstance(v, float) and math.isnan(v): return None
    if isinstance(v, (int, float, str, bool)): return v
    if isinstance(v, (bytes, bytearray)): return v.decode(errors='ignore')
    return str(v)


code = sys.stdin.read()
try:
    c = sqlite3.connect(sys.argv[1]); c.text_factory = lambda b: b.decode(errors='ignore')
    tabs = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    dfs = {t: pd.read_sql_query(f'SELECT * FROM "{t}"', c) for t in tabs}
    c.close()
    env = {'pd': pd, 'np': np, 'dfs': dfs}
    exec(code, env)
    r = env.get('result')
    if isinstance(r, pd.DataFrame): rows = [list(x) for x in r.itertuples(index=False, name=None)]
    elif isinstance(r, pd.Series): rows = [[x] for x in r.tolist()]
    elif isinstance(r, (list, tuple)): rows = [list(x) if isinstance(x, (list, tuple)) else [x] for x in r]
    elif r is None: print(json.dumps({'status': 'noresult'})); sys.exit()
    else: rows = [[r]]
    print(json.dumps({'status': 'ok', 'rows': [[js(v) for v in row] for row in rows[:5000]]}))
except Exception as e:
    print(json.dumps({'status': 'error', 'msg': f'{type(e).__name__}: {e}'[:200]}))
