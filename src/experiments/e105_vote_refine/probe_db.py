#!/usr/bin/env python3
"""从原库确定性派生探针库(不使用 test-suite 库)。

两个真正等价的查询在任何数据库实例上结果都相同;在原库上结果相同、在探针库上结果不同,
就说明它们逻辑不同,原库上的"同意"是巧合。
  dup   每张表所有行复制一份       → 暴露多重性差异(DISTINCT、连接去重、COUNT vs COUNT DISTINCT)
  half0 每张表只留 rowid 为偶数的行 → 暴露过滤 / 连接逻辑差异
  half1 每张表只留 rowid 为奇数的行
  rev   按 rowid 逆序插入           → 暴露依赖物理顺序的差异(无 ORDER BY 的 LIMIT、排序并列)
用 CREATE TABLE AS SELECT 复制(保留列名与列亲和性,不带主键 / 唯一 / 外键约束,否则复制行会被拒);视图不复制。
输出 src/runs/_probe_db/<kind>/<db>/<db>.sqlite。
"""
import os, sqlite3, sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DB, ORIG, PROBE_KINDS, probe_path


def build(db):
    src = ORIG(db)
    con0 = sqlite3.connect(f'file:{src}?mode=ro', uri=True)
    tabs = [r[0] for r in con0.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    con0.close()
    made = []
    for kind in PROBE_KINDS:
        dst = probe_path(kind, db)
        if os.path.exists(dst):
            made.append(kind); continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + '.tmp'
        if os.path.exists(tmp):
            os.remove(tmp)
        con = sqlite3.connect(tmp)
        con.execute('ATTACH DATABASE ? AS src', (src,))
        for name in tabs:
            q = '"' + name.replace('"', '""') + '"'
            if kind == 'dup':
                con.execute(f'CREATE TABLE main.{q} AS SELECT * FROM src.{q}')
                con.execute(f'INSERT INTO main.{q} SELECT * FROM src.{q}')
            elif kind in ('half0', 'half1'):
                par = 0 if kind == 'half0' else 1
                try:
                    con.execute(f'CREATE TABLE main.{q} AS SELECT * FROM src.{q} WHERE rowid % 2 = {par}')
                except sqlite3.OperationalError:            # WITHOUT ROWID 表:整表保留
                    con.execute(f'CREATE TABLE main.{q} AS SELECT * FROM src.{q}')
            else:
                try:
                    con.execute(f'CREATE TABLE main.{q} AS SELECT * FROM src.{q} ORDER BY rowid DESC')
                except sqlite3.OperationalError:
                    con.execute(f'CREATE TABLE main.{q} AS SELECT * FROM src.{q}')
        con.commit()
        con.execute('DETACH DATABASE src')
        con.close()
        os.replace(tmp, dst)
        made.append(kind)
    return db, len(tabs), made


if __name__ == '__main__':
    dbs = sorted(set(DB))
    with ProcessPoolExecutor(max_workers=8) as ex:
        for db, n, made in ex.map(build, dbs):
            sizes = ' '.join(f'{k}={os.path.getsize(probe_path(k, db))/1e6:.1f}MB' for k in made)
            print(f'  {db:<28} {n:2d} 表 | {sizes}', flush=True)
    print(f'完成:{len(dbs)} 个库 × {len(PROBE_KINDS)} 种探针')
