#!/usr/bin/env python3
"""e081 step 1: build the per-turn x per-candidate CACHE for contrastive-evidence design.

For each of the 1203 SParC dev turns, records for all 8 deployment-stack candidates:
  - repaired SQL (R1 join + R2 value, exactly as the deployed stack does)
  - test-suite EX correctness (= the official TS metric, via t2sql.genutil.ex_correct)
  - execution signature on the real DB (rows-set, n_cols) + status/n_rows
  - the exec-consensus pick and whether it is correct

Substrate for: (a) how correlated the 8 candidates really are, (b) dissecting the ~133-turn
selection layer (correct in pool, not picked). OFFLINE, CPU-only.
Output: src/experiments/e081_contrastive/cache.jsonl
"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e022_constraint_audit'))
from t2sql import executor
from t2sql.genutil import ex_correct
_saved = sys.argv; sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support  # noqa
from audit import load_schema  # noqa
sys.argv = _saved

POOL = ['e055_retr_k6', 'e054_retrieval', 'e056_retr_k8', 'e057_retr_embed',
        'e005_full_qwen', 'e007_mult_qwen', 'e020_think_iso_retrieval']
# e081 step 38: the multi-paradigm retrieval candidates the user proposed were ALREADY generated -
# BM25 lexical (e063), skeleton/structure (e062), derivation trace (e060), soft shape (e065),
# skeleton+join (e068), no-retrieval think (e018), online repair (e030), plan (e064) - plus the
# older no-think retrieval variants. All have full 1203-turn coverage.
EXTRA = ['e063_bm25', 'e060_derive', 'e065_softshape', 'e068_skel_join', 'e018_plain_think_qwen',
         'e062_skeleton_demo', 'e030_online_repair', 'e064_gplan', 'e013_iso_retrieval_qwen',
         'e015_embed_retrieval_qwen', 'e016_ctxembed_qwen', 'e010_slotvalue_qwen',
         'e012_rolestate_qwen']
NAMES = POOL + ['NL_only'] + EXTRA
_SCH = load_schema('sparc'); _TSUP = train_join_support('sparc', _SCH); _FSUP = {}


def repair(sql, db):
    if db not in _FSUP:
        _FSUP[db] = full_support(db, _SCH[db], _TSUP)
    dbp = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
    s1, _, _ = repair_join(sql, _SCH[db], _FSUP[db])
    if s1: sql = s1
    s2, _, _ = repair_value(sql, dbp)
    if s2: sql = s2
    return sql


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    return d


_RUNS = None


def _init():
    global _RUNS
    _RUNS = {c: load(c) for c in POOL}
    _RUNS['NL_only'] = load('e043_nlonly_clean')
    for e in EXTRA: _RUNS[e] = load(e)
    _RUNS['_meta'] = load('e017_think_qwen')


def work(k):
    m = _RUNS['_meta'][k]
    db, gold = m['db_id'], m['gold']
    rec = {'dialog_id': k[0], 'turn_id': k[1], 'db_id': db, 'gold': gold,
           'question': m.get('question', ''), 'cands': []}
    sigs = {}
    for nm in NAMES:
        t = _RUNS[nm].get(k)
        raw = (t or {}).get('pred_sql', '') or ''
        try:
            sql = repair(raw, db) if raw else ''
        except Exception:
            sql = raw
        ex = executor.run(sql or '', db)
        ok_exec = (ex.status == 'ok')
        sg = (tuple(sorted(ex.rows)), len(ex.columns)) if ok_exec else None
        sig_id = None
        if ok_exec and ex.n_rows > 0:
            sig_id = sigs.setdefault(sg, len(sigs))
        rec['cands'].append({
            'name': nm, 'raw': raw, 'sql': sql,
            'repaired': bool(raw) and sql != raw,
            'ts': bool(ex_correct(sql, gold, db)) if sql else False,
            'status': ex.status, 'n_rows': ex.n_rows, 'n_cols': len(ex.columns),
            'sig': sig_id,
        })
    groups = defaultdict(list)
    for i, c in enumerate(rec['cands']):
        if c['sig'] is not None:
            groups[c['sig']].append(i)
    if groups:
        bs = max(groups, key=lambda g: (len(groups[g]), -min(groups[g])))
        pick = min(groups[bs])
    else:
        pick = 0
    rec['pick'] = pick
    rec['pick_ok'] = rec['cands'][pick]['ts']
    rec['oracle_ok'] = any(c['ts'] for c in rec['cands'])
    rec['group_sizes'] = {str(g): len(v) for g, v in groups.items()}
    return rec


def main():
    meta = load('e017_think_qwen')
    keys = sorted(meta, key=lambda k: (int(k[0]), k[1]))
    out = os.environ.get('OUT', 'src/experiments/e081_contrastive/cache.jsonl')
    n = pick_ok = orc = 0
    with open(out, 'w', encoding='utf-8') as f, \
         ProcessPoolExecutor(max_workers=int(os.environ.get('W', '20')), initializer=_init) as ex:
        for rec in ex.map(work, keys, chunksize=4):
            n += 1; pick_ok += rec['pick_ok']; orc += rec['oracle_ok']
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            if n % 100 == 0:
                print(f'  {n}/{len(keys)}  pick {100*pick_ok/n:.2f}  oracle {100*orc/n:.2f}', flush=True)
    print(f'\nDONE n={n}  QM-TS(pick)={100*pick_ok/n:.2f} (target 70.49)  '
          f'oracle={100*orc/n:.2f} (target 81.55)', flush=True)


if __name__ == '__main__':
    main()
