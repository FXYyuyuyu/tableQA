"""e278 自造测试库判对(无副作用模块):原库 + SUITE 下该库全部副本都与 gold 一致才算对(官方语义:postprocess + 删 DISTINCT、多重集、列可置换、gold 含 ORDER BY 时行序有关)。
用法:import tsjudge as TJ; TJ.SUITE = 目录; TJ.judge((sql, gold, db)) -> ((sql, gold, db), (原库对, 测试库对, 第几个副本不同))"""
import glob, os, sqlite3, sys, time
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
if os.path.join(REPO, 'src') not in sys.path: sys.path[:0] = [REPO, os.path.join(REPO, 'src')]
from mtsql.common import bootstrap_paths; bootstrap_paths()
from eval.exec_eval import postprocess, remove_distinct, result_eq
SUITE = None; NMAX = 999


def run(path, sql):
    try:
        con = sqlite3.connect(f'file:{path}?mode=ro', uri=True); con.text_factory = lambda b: b.decode(errors='ignore')
        t0 = time.time(); con.set_progress_handler(lambda: 1 if time.time() - t0 > 5 else 0, 10000)
        r = con.execute(sql).fetchall(); con.close(); return r
    except Exception: return None


def judge(a):
    sql, gold, db = a
    if not (sql or '').strip(): return a, (False, False, 0)
    try: p, g = remove_distinct(postprocess(sql)), remove_distinct(postprocess(gold))
    except Exception: return a, (False, False, 0)
    om = 'order by' in g.lower()
    orig = os.path.join(REPO, 'data', 'sparc', 'database', db, db + '.sqlite')
    rp, rg = run(orig, p), run(orig, g)
    if not (rp is not None and rg is not None and result_eq(rp, rg, om)): return a, (False, False, 0)
    paths = sorted(glob.glob(os.path.join(SUITE, db, '*.sqlite')))[:NMAX]
    for i, path in enumerate(paths):
        rp, rg = run(path, p), run(path, g)
        if rg is None: continue
        if rp is None or not result_eq(rp, rg, om): return a, (True, False, i + 1)
    return a, (True, True, len(paths))
