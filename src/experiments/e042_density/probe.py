#!/usr/bin/env python3
"""e042 Phase-0 probe (zero-API): is schema-pruning + denser retrieval worth building?

Measures on the e017 dev traces (the training-free stack's own outputs):
  (A) SCHEMA-PRUNING CEILING
      - full-DDL tokens per turn (exact, via the real get_db_prompt) vs oracle-pruned tokens
        (keep only the tables/columns the GOLD sql needs) -> prompt-shrink %.
      - LINKING-ERROR AVOIDABILITY: of WRONG turns, how many reach for a table/column that is NOT in
        gold's set (i.e. an irrelevant schema item that oracle-pruning would have REMOVED) -> the
        ceiling of linking-error reduction from pruning.
  (B) BUDGET FREED -> how many 500-tok transition demos fit in the saved space.

Usage: PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python \
          src/experiments/e042_density/probe.py
"""
import json
import os
import sys
from collections import defaultdict
from types import SimpleNamespace

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e022_constraint_audit'))

import sqlglot
from sqlglot import exp
from t2sql.genutil import ex_correct
from audit import load_schema


def items(sql, tabcols):
    """(tables, columns) schema items used by a SQL, columns as bare names lowercased."""
    try:
        ast = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception:
        return set(), set()
    tabs = {t.name.lower() for t in ast.find_all(exp.Table) if t.name}
    cols = {c.name.lower() for c in ast.find_all(exp.Column) if c.name}
    return tabs, cols


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b')
    from mtsql.gen.structured import StructuredPrompter
    cfg = SimpleNamespace(dataset='sparc', model='Qwen3-8B', api_key='dummy',
                          base_url='http://localhost:8017/v1', run_dir='src/experiments/e042_density/_pm',
                          prompt_mode='structured', history_mode='response', structured_demos=True,
                          component_edit=False, rolestate=False, multiplicity_rule=False,
                          schema_mode='ddl', transition_k=0, proj_conv=False)
    os.makedirs(cfg.run_dir, exist_ok=True)
    pm = StructuredPrompter(cfg)
    SCH = load_schema('sparc')

    rows = [json.loads(l) for l in open('src/runs/e017_think_qwen/traces.jsonl', encoding='utf-8') if l.strip()]
    ddl_tok = {}
    full_toks, prune_toks = [], []
    n = wrong = avoidable = 0
    tot_cols_l, gold_cols_l = [], []
    for t in rows:
        db = t['db_id']
        sch = SCH[db]
        if db not in ddl_tok:
            ddl_tok[db] = len(tok(pm._pm.get_db_prompt(pm._args, db))['input_ids'])
        full = ddl_tok[db]
        tot_cols = sum(len(cs) for cs in sch['tab_cols'].values())
        gtabs, gcols = items(t['gold'], sch['tab_cols'])
        # oracle-pruned DDL token estimate: DDL is ~linear in columns kept (gold tables' columns)
        kept_cols = sum(len(sch['tab_cols'].get(tb, set())) for tb in gtabs) or 1
        pruned = int(full * kept_cols / max(tot_cols, 1))
        full_toks.append(full)
        prune_toks.append(pruned)
        tot_cols_l.append(tot_cols)
        gold_cols_l.append(len(gcols))

        n += 1
        ok = ex_correct(t['pred_sql'], t['gold'], db)
        if not ok:
            wrong += 1
            ptabs, pcols = items(t['pred_sql'], sch['tab_cols'])
            # pred reaches for a table/col NOT in gold's set -> oracle pruning (keep gold set) removes it
            extra_tab = ptabs - gtabs
            extra_col = pcols - gcols
            if extra_tab or extra_col:
                avoidable += 1

    import statistics as s
    print(f'dev turns={n}  wrong={wrong} ({100*wrong/n:.0f}%)\n')
    print('=== (A1) SCHEMA-PRUNING PROMPT SHRINK ===')
    print(f'  full-DDL tokens : mean={int(s.mean(full_toks))}  p50={int(s.median(full_toks))}  max={max(full_toks)}')
    print(f'  oracle-pruned   : mean={int(s.mean(prune_toks))}  p50={int(s.median(prune_toks))}')
    print(f'  -> shrink mean = {100*(1-s.mean(prune_toks)/s.mean(full_toks)):.0f}%  '
          f'(schema is {100*s.mean(full_toks)/1776:.0f}% of the 1776-tok prompt)')
    print(f'  cols/DB: total mean={s.mean(tot_cols_l):.0f}  gold-needed mean={s.mean(gold_cols_l):.1f}  '
          f'-> {100*s.mean(gold_cols_l)/s.mean(tot_cols_l):.0f}% of columns are gold-relevant')
    print(f'\n=== (A2) LINKING-ERROR AVOIDABILITY (ceiling) ===')
    print(f'  wrong turns whose pred reaches a schema item OUTSIDE gold set: {avoidable}/{wrong} = '
          f'{100*avoidable/wrong:.0f}% of errors  (= max linking-error reduction if pruning were oracle)')
    print(f'  as fraction of ALL turns: {avoidable}/{n} = {100*avoidable/n:.1f}pp of QM-TS headroom')
    saved = int(s.mean(full_toks) - s.mean(prune_toks))
    print(f'\n=== (B) BUDGET FREED ===')
    print(f'  ~{saved} tok freed on avg -> room for ~{saved//500} extra 500-tok transition demos '
          f'(vs current 1.03 injected)')


if __name__ == '__main__':
    main()
