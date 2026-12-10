#!/usr/bin/env python3
"""e296 用户第 2 点:取值的大小写 / 空格格式错误。复刻栈提交(train 自造测试库 / dev 官方)中答错的轮:
若把我们 SQL 里与 gold 字面值只差格式(忽略大小写、首尾空格、内部空格)的字面值换成 gold 的写法即答对 ⇒ 格式错误。
另统计 gold 字面值的写法来源:= 库存原值 / = 问句原文 / 两者都是,决定不看 gold 的修复应向哪边对齐。"""
import json, os, re, sqlite3, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e286_em_select'), os.path.join(REPO, 'src/experiments/e295_dedupe')]
import sqlglot
from sqlglot import exp
import j5 as J
norm = lambda v: re.sub(r'\s+', '', str(v)).lower()


def lits(sql):
    try: a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return []
    out = []
    for c in a.find_all(exp.EQ, exp.Like, exp.NEQ, exp.In):
        for l in c.find_all(exp.Literal):
            if l.is_string:
                col = c.this if isinstance(c, exp.In) else (c.left if isinstance(c.left, exp.Column) else c.right)
                out.append((l.this, col.name if isinstance(col, exp.Column) else None))
    return out


def stored(db, col, v):
    """该列(任一表)里与 v 只差格式的库存值。"""
    p = f'{REPO}/data/sparc/database/{db}/{db}.sqlite'; con = sqlite3.connect(f'file:{p}?mode=ro', uri=True); out = set()
    for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        cs = [r[1] for r in con.execute(f'PRAGMA table_info("{t}")').fetchall()]
        for c in cs:
            if col and c.lower() != col.lower(): continue
            try:
                for (x,) in con.execute(f'SELECT DISTINCT "{c}" FROM "{t}" WHERE LOWER(REPLACE(TRIM("{c}"), \' \', \'\')) = ? LIMIT 3', (norm(v),)).fetchall(): out.add(str(x))
            except Exception: pass
    con.close(); return out


def main():
    import em_class as EC
    for sp in ('train', 'dev'):
        S, T = EC.load(sp)
        J_ = J.jtrain if sp == 'train' else J.jdev
        fixes = []; src = Counter()
        for t in T:
            ch = S.select(t); gl = lits(t['gold']); pl = lits(ch['sql'])
            for gv, gc in gl:                                       # gold 字面值的写法来源
                st = stored(t['db'], gc, gv)
                inq = gv.strip('%') in t['q']
                src[('库存原值' if gv.strip('%') in st else '非库存原值') + ' · ' + ('问句原文' if inq else '非问句原文')] += 1
            if ch['ok']: continue
            new = ch['sql']; hit = False
            for pv, pc in pl:
                for gv, gc in gl:
                    if pv != gv and norm(pv) == norm(gv): new = new.replace(f"'{pv}'", f"'{gv}'").replace(f'"{pv}"', f"'{gv}'"); hit = True
            if hit: fixes.append((new, t['gold'], t['db'], ch['sql']))
        with ProcessPoolExecutor(20) as ex: OK = list(ex.map(J_, [(a, b, c) for a, b, c, _ in fixes], chunksize=2))
        print(f'== {sp}:答错的提交中只差字面值格式 {len(fixes)} 轮,换成 gold 写法后答对 {sum(OK)} 轮')
        for (a, b, c, o), k in zip(fixes, OK):
            if k: print(f'   [{c}] 我们 {o[:100]}\n        gold {b[:100]}')
        print('   gold 字面值写法来源:', dict(src))


if __name__ == '__main__':
    main()
