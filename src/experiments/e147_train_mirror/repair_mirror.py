#!/usr/bin/env python3
"""给 train 镜像集 8 条候选的 traces 补上与 dev 相同的 R1/R2 修复(dev 通道 SQL 已修复,见 reserve_pool/chan_eval.py)。
R1 连接修复只用外键约束:dev 库不在 train 里,本就拿不到训练集连接支持集;若对镜像库用训练集支持集,会用到镜像对话自身的 gold。
R2 取值修复用原库真实取值(推理时本就可见)。输出 repaired.json:{run: {"dialog_id|turn_id": sql}}。"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
from mtsql.common import bootstrap_paths
bootstrap_paths()
_sv = sys.argv; sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support  # noqa
from audit import load_schema  # noqa
sys.argv = _sv
SCH = load_schema('sparc')
RUNS = ['e147_e055fp', 'e147_plan2', 'e147_edit', 'e147_e057fp', 'e147_e005', 'e147_e007', 'e147_chainrw_v2', 'e147_compedit']


def rep(a):
    key, sql, db = a
    if not sql: return key, sql
    try:
        s1, _, _ = repair_join(sql, SCH[db], full_support(db, SCH[db], {}))     # 只用外键,不用训练集支持集
        if s1: sql = s1
        s2, _, _ = repair_value(sql, os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
        return key, (s2 or sql)
    except Exception:
        return key, sql


if __name__ == '__main__':
    out = {}; changed = 0; total = 0
    for r in RUNS:
        jobs = []
        for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l)
            jobs.append((f'{t["dialog_id"]}|{t["turn_id"]}', (t['pred_sql'] or '').strip(), t['db_id']))
        with ProcessPoolExecutor(max_workers=16) as ex: res = dict(ex.map(rep, jobs, chunksize=32))
        out[r] = res
        c = sum(1 for k, s, db in jobs if res[k] != s); changed += c; total += len(jobs)
        print(f'{r:<20} 改写 {c}/{len(jobs)}', flush=True)
    json.dump(out, open('src/experiments/e147_train_mirror/repaired.json', 'w'), ensure_ascii=False)
    print(f'合计改写 {changed}/{total}')
