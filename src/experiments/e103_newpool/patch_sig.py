#!/usr/bin/env python3
"""更正簇签名:为 cache27*.jsonl 的每个候选补 rhash(排序后行集的哈希)。

★口径错误更正:此前 diagnose / signals / rules / conf_eval 对非空结果用
('ROWS', SQL 文本, 行数, 列数) 作为簇签名 —— 实际是**按 SQL 文本聚类**,而部署规则是
**按执行结果聚类**(排序后行集, 列数)。写法不同但结果相同的候选被拆进不同的簇,
票数被系统性低估、"执行结果种数"被高估。补上真实行集签名后须重跑全部池级分析。
"""
import hashlib, json, os, sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

HERE = os.path.dirname(os.path.abspath(__file__))


def work(r):
    for c in r['cands']:
        c['rhash'] = None
        if c['cols'] is None or not c['sql']:
            continue
        e = executor.run(c['sql'], r['db_id'])
        if e.status == 'ok':
            c['rhash'] = hashlib.sha1(repr(tuple(sorted(e.rows))).encode('utf-8')).hexdigest()[:16]
    return r


if __name__ == '__main__':
    for name in ('cache27.jsonl', 'cache27_old.jsonl'):
        p = os.path.join(HERE, name)
        rows = [json.loads(l) for l in open(p, encoding='utf-8')]
        with ProcessPoolExecutor(max_workers=16) as pool:
            rows = list(pool.map(work, rows, chunksize=16))
        with open(p, 'w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        txt, rst, diff = [], [], 0
        for r in rows:
            ok = [c for c in r['cands'] if c['cols'] is not None]
            a = {('E', tuple(c['cols'])) if c['n_rows'] == 0 else ('T', c['sql'], c['n_rows'], c['n_cols'])
                 for c in ok}
            b = {('E', tuple(c['cols'])) if c['n_rows'] == 0 else ('R', c['rhash'], c['n_cols'])
                 for c in ok}
            txt.append(len(a)); rst.append(len(b)); diff += len(a) != len(b)
        print(f'{name}: 平均簇数 按SQL文本 {sum(txt)/len(txt):.2f} → 按执行结果 {sum(rst)/len(rst):.2f};'
              f'簇结构不同的轮 {diff}/{len(rows)}', flush=True)
