#!/usr/bin/env python3
"""Items 2-4: per-turn predictions, training-data samples, candidate overlap. All offline from traces.

Usage: PYTHONPATH=src:. python src/experiments/e044_audit/export_data.py
"""
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e022_constraint_audit'))
from t2sql.genutil import ex_correct
from t2sql import executor

OUT = 'docs/audit_export'
os.makedirs(f'{OUT}/per_turn', exist_ok=True)
os.makedirs(f'{OUT}/train_samples', exist_ok=True)
SQL_RE = re.compile(r'(?is)SQL\s*:\s*(SELECT.+?)(?:\n|$)')


def load(run):
    d = []
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            d.append(json.loads(l))
    return d


def denotation(sql, db):
    ex = executor.run(sql or '', db)
    return {'status': ex.status, 'n_rows': ex.n_rows, 'columns': ex.columns[:8],
            'sample_rows': ex.rows[:3]}


# ---------- Item 2: per-turn prediction files ----------
def per_turn(run, tag):
    rows = load(run)
    by = defaultdict(dict)
    for t in rows:
        by[t['dialog_id']][t['turn_id']] = t
    out = []
    for t in rows:
        d, ti = t['dialog_id'], t['turn_id']
        prior = [by[d][j] for j in range(ti) if j in by[d]]
        raw = t.get('response', '') or ''
        m = SQL_RE.search(raw)
        raw_sql = m.group(1).strip() if m else ''
        ts = bool(ex_correct(t['pred_sql'], t['gold'], t['db_id']))
        # single-db EX = denotation match on main db
        pex = executor.run(t['pred_sql'], t['db_id'])
        gex = executor.run(t['gold'], t['db_id'])
        ex = (pex.status == 'ok' and gex.status == 'ok'
              and sorted(pex.rows) == sorted(gex.rows))
        out.append({
            'db_id': t['db_id'], 'interaction_id': d, 'turn_id': ti,
            'question_history': [p['question'] for p in prior],
            'gold_sql_history': [p['gold'] for p in prior],
            'pred_sql_history': [p['pred_sql'] for p in prior],
            'current_question': t['question'], 'gold_sql': t['gold'],
            'raw_response': raw, 'raw_pred_sql': raw_sql, 'postprocessed_sql': t['pred_sql'],
            'em': None, 'ex': int(ex), 'ts': int(ts)})
    with open(f'{OUT}/per_turn/{tag}.jsonl', 'w', encoding='utf-8') as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + '\n')
    return len(out)


# ---------- Item 4: candidate overlap (6 branches) ----------
CONFIGS = ['e017_think_qwen', 'e014_iso_reason_qwen', 'e023_ds7b_dev', 'e005_full_qwen',
           'e020_think_iso_retrieval', 'e007_mult_qwen']
BRANCH_CFG = {'e017_think_qwen': 'structured+think, 4-shot, ddl',
              'e014_iso_reason_qwen': 'structured+think, transition_k2+iso+reason',
              'e023_ds7b_dev': 'ds7b(second model), structured+think',
              'e005_full_qwen': 'CoE-wrap base, no-think',
              'e020_think_iso_retrieval': 'structured+think, transition_k2+iso',
              'e007_mult_qwen': 'structured, multiplicity-rule'}


def candidate_overlap():
    runs = {c: {} for c in CONFIGS}
    for c in CONFIGS:
        for t in load(c):
            runs[c][(str(t['dialog_id']), t['turn_id'])] = t
    keys = sorted(runs[CONFIGS[0]], key=lambda k: (int(k[0]), k[1]))
    out = []
    for k in keys:
        t0 = runs[CONFIGS[0]][k]
        db, gold = t0['db_id'], t0['gold']
        branches = []
        for c in CONFIGS:
            t = runs[c].get(k)
            if t is None:
                continue
            raw = t.get('response', '') or ''
            m = SQL_RE.search(raw)
            branches.append({
                'branch': c, 'config': BRANCH_CFG[c],
                'raw_sql': (m.group(1).strip() if m else ''),
                'postprocessed_sql': t['pred_sql'],
                'ts_correct': int(bool(ex_correct(t['pred_sql'], gold, db))),
                'denotation': denotation(t['pred_sql'], db)})
        n_corr = sum(b['ts_correct'] for b in branches)
        out.append({'db_id': db, 'interaction_id': k[0], 'turn_id': k[1],
                    'current_question': t0['question'], 'gold_sql': gold,
                    'n_branches': len(branches), 'n_ts_correct': n_corr,
                    'oracle_has_answer': int(n_corr > 0), 'branches': branches})
    with open(f'{OUT}/candidate_overlap.jsonl', 'w', encoding='utf-8') as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + '\n')
    return len(out)


# ---------- Item 3: training data samples ----------
def train_samples():
    srcs = {
        'SQL_only_SFT_B0': 'src/experiments/e034_sft/data/sft_b0.jsonl',
        'predicted_history_SFT_B1': 'src/experiments/e034_sft/data/sft_b1.jsonl',
        'think_predhist_SFT_APTHINK': 'src/experiments/e041_think_star/A-P-THINK.jsonl',
        'same_state_DPO': 'src/experiments/e038_evr_sft/data/dpo_pairs.jsonl',
        'cascade_recovery_e043': 'src/experiments/e043_cascade/corpus.jsonl',
        'five_branch_trajectories': 'src/experiments/e038_evr_sft/data/evr_trajectories.jsonl',
    }
    summary = {}
    for name, path in srcs.items():
        if not os.path.exists(path):
            continue
        rows = [json.loads(l) for l in open(path, encoding='utf-8')][:50]
        with open(f'{OUT}/train_samples/{name}.jsonl', 'w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        summary[name] = {'path': path, 'sampled': len(rows)}
    return summary


if __name__ == '__main__':
    print('Item2 per-turn:')
    for run, tag in [('e017_think_qwen', 'e017'), ('b0_e2_eval', 'B0_SFT'), ('b1_e2_eval', 'B1_SFT')]:
        print(f'  {tag}: {per_turn(run, tag)} turns -> {OUT}/per_turn/{tag}.jsonl')
    print('Item3 train samples:')
    for k, v in train_samples().items():
        print(f'  {k}: {v["sampled"]} -> {OUT}/train_samples/{k}.jsonl')
    print('Item4 candidate overlap:')
    print(f'  {candidate_overlap()} turns x 6 branches -> {OUT}/candidate_overlap.jsonl')
