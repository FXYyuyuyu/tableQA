#!/usr/bin/env python3
"""e115 单链评测:对新 run 施加与池内候选相同的 R1/R2 修复,用官方 test-suite 判对错,
给出首轮 / 追问轮 / 全量准确率,并与缓存里的 e055 做 McNemar(门槛见 PREREG.md)。
用法:python chan_eval.py <run_dir> [<run_dir> ...]"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
from mtsql.common import bootstrap_paths
bootstrap_paths()
from t2sql.genutil import ex_correct
_sv = sys.argv; sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support  # noqa
from audit import load_schema  # noqa
sys.argv = _sv
SCH = load_schema('sparc'); TSUP = train_join_support('sparc', SCH); FS = {}


def rep(sql, db):
    if db not in FS: FS[db] = full_support(db, SCH[db], TSUP)
    try:
        s1, _, _ = repair_join(sql, SCH[db], FS[db])
        if s1: sql = s1
        s2, _, _ = repair_value(sql, os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
        return s2 or sql
    except Exception:
        return sql


def job(a):
    key, sql, gold, db = a
    s = rep(sql, db) if sql else ''
    return key, s, (bool(ex_correct(s, gold, db)) if s else False)


R = [json.loads(l) for l in open(os.environ.get('CACHE', 'src/experiments/e081_contrastive/cache.jsonl'), encoding='utf-8')]   # e220
KEY = {(str(r['dialog_id']), r['turn_id']): i for i, r in enumerate(R)}
base = {i: bool(r['cands'][0]['ts']) for i, r in enumerate(R)}          # e055 槽
first = {i for i, r in enumerate(R) if r['turn_id'] == 0}


def mcnemar(a, b, idx):
    w = sum(1 for i in idx if b[i] and not a[i]); l = sum(1 for i in idx if a[i] and not b[i])
    n = w + l; chi = (abs(w - l) - 1) ** 2 / n if n else 0.0
    return w, l, chi


OUTP = os.environ.get('CHAN_OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'chan_eval.json'))   # e220
out = json.load(open(OUTP, encoding='utf-8')) if os.path.exists(OUTP) else {}   # 增量合并,避免覆盖已评通道
for rd in sys.argv[1:]:
    T = {}
    for line in open(os.path.join(rd, 'traces.jsonl'), encoding='utf-8'):
        t = json.loads(line); k = KEY.get((str(t['dialog_id']), t['turn_id']))
        if k is not None: T[k] = t['pred_sql'] or ''
    jobs = [(k, T[k], R[k]['gold'], R[k]['db_id']) for k in sorted(T)]
    with ProcessPoolExecutor(max_workers=20) as ex:
        res = {k: (s, ok) for k, s, ok in ex.map(job, jobs, chunksize=8)}
    ts = {k: v[1] for k, v in res.items()}
    all_i = sorted(ts); f_i = [i for i in all_i if i in first]; r_i = [i for i in all_i if i not in first]
    name = os.path.basename(rd.rstrip('/'))
    qm = 100 * sum(ts.values()) / len(all_i)
    fa = 100 * sum(ts[i] for i in f_i) / len(f_i); ra = 100 * sum(ts[i] for i in r_i) / len(r_i)
    bq = 100 * sum(base[i] for i in all_i) / len(all_i)
    bf = 100 * sum(base[i] for i in f_i) / len(f_i); br = 100 * sum(base[i] for i in r_i) / len(r_i)
    w, l, chi = mcnemar(base, ts, f_i); wa, la, chia = mcnemar(base, ts, all_i)
    print(f'\n=== {name}(覆盖 {len(all_i)} 轮)')
    print(f'  首轮   {fa:.2f}  (e055 {bf:.2f},Δ {fa-bf:+.2f};赢 {w} / 输 {l},McNemar χ²={chi:.2f})')
    print(f'  追问轮 {ra:.2f}  (e055 {br:.2f},Δ {ra-br:+.2f})')
    print(f'  全量   {qm:.2f}  (e055 {bq:.2f},Δ {qm-bq:+.2f};赢 {wa} / 输 {la},McNemar χ²={chia:.2f})')
    gate1 = fa > bf and chi >= 2.71
    gate2 = qm >= bq - 0.50
    print(f'  单链门:首轮提升且 χ²≥2.71(p<0.10) {"PASS" if gate1 else "FAIL"};全量 ≥ e055−0.50 {"PASS" if gate2 else "FAIL"}')
    out[name] = dict(first=fa, rest=ra, qm=qm, base_first=bf, base_qm=bq, win_first=w, loss_first=l,
                     chi_first=chi, gate1=bool(gate1), gate2=bool(gate2),
                     sql={str(k): v[0] for k, v in res.items()}, ts={str(k): v[1] for k, v in res.items()})
json.dump(out, open(OUTP, 'w'), ensure_ascii=False, indent=1)
print('\n写出 chan_eval.json(含修复后 SQL 与判对结果,供栈级替换使用)')
