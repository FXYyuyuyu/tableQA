#!/usr/bin/env python3
"""Item 1: experiment ledger CSV. One row per run: config attributes (from run config.yaml) + metrics
(from metrics.json). P4 (exec-grounding ensemble) and Rose-SQL B0-B4 (user's replication) added manually.

Usage: PYTHONPATH=src:. python src/experiments/e044_audit/export_ledger.py
"""
import csv
import json
import os
import glob

OUT = 'docs/audit_export'
os.makedirs(OUT, exist_ok=True)

# runs the user explicitly asked for, mapped to a readable family label
FAMILY = {
    'e017_think_qwen': 'e017 (training-free think, DEPLOY base)',
    'e017_goldH_eval': 'e017 gold-H',
    'e005_full_qwen': 'e005 CoE base', 'e001_m0_parity': 'e001 CoE parity',
    'b0_e2_eval': 'B0 SQL-only SFT (pred-H)', 'b0_goldH_eval': 'B0 SQL-only SFT (gold-H)',
    'b1_e2_eval': 'B1 pred-H SFT (pred-H)', 'b1_goldH_eval': 'B1 pred-H SFT (gold-H)',
    'e012_rolestate_qwen': 'Role-State (Rose C1 repro)',
    'e013_iso_retrieval_qwen': 'iso-retrieval', 'e014_iso_reason_qwen': 'iso+reasoning retrieval',
    'e015_embed_retrieval_qwen': 'bge-embed retrieval', 'e016_ctxembed_qwen': 'ctx-embed retrieval',
    'e008c_transition_qwen': 'transition retrieval (Pi analog)',
    'e029_mschema_qwen': 'M-Schema', 'e028_frame_qwen': 'frame prompt',
    'e008a_state_hist': 'state-carried history', 'e008b_binding': 'component-edit binding',
    'dpo_b0_predicted': 'Same-State DPO (pred-H)', 'dpo_b0_gold': 'Same-State DPO (gold-H)',
    'planir_b_predicted': 'PlanIR-SFT IR (pred-H)', 'planir_b_gold': 'PlanIR-SFT IR (gold-H)',
    'star_apthink_predicted': 'think-STaR-SFT (pred-H)', 'star_apthink_gold': 'think-STaR-SFT (gold-H)',
    'e043_eval_predicted': 'e043 cascade-recovery (pred-H)', 'e043_eval_gold': 'e043 cascade-recovery (gold-H)',
    'e042_prune_oracle': 'schema-prune ORACLE', 'e042_prune_llm': 'schema-prune LLM',
    'e042_prune_heuristic': 'schema-prune token-heuristic', 'e042_layerA': 'layer-A transition inject (k=5)',
    'e030_online_repair': 'R1/R2 constraint repair', 'e030b_history_repair': 'R1/R2 + history repair',
}


def cfg_attrs(run):
    p = f'src/runs/{run}/config.yaml'
    c = {}
    if os.path.exists(p):
        for l in open(p):
            if ':' in l and not l.strip().startswith('#'):
                k, v = l.split(':', 1)
                c[k.strip()] = v.strip()
    hs = c.get('history_source', 'gold' if 'gold' in run.lower() else 'predicted')
    schema = c.get('schema_mode', 'ddl')
    demos = []
    if c.get('structured_demos') == 'true':
        demos.append('4-shot')
    tk = int(c.get('transition_k', 0) or 0)
    if tk:
        demos.append(f'transition_k={tk}' + ('+iso' if c.get('transition_iso') == 'true' else '')
                     + ('+bge' if c.get('transition_embed') == 'true' else ''))
    if c.get('rolestate') == 'true':
        demos.append('rolestate')
    post = []
    if c.get('value_snap') == 'true':
        post.append('value_snap')
    if c.get('online_repair') == 'true':
        post.append('R1R2')
    if c.get('history_repair') == 'true':
        post.append('hist_repair')
    return {'base': c.get('model', 'Qwen3-8B'), 'history_source': hs,
            'prompt_template': c.get('prompt_mode', '?') + ('+think' if c.get('think') == 'true' else '+nothink'),
            'schema_format': schema, 'demos_retrieval': '|'.join(demos) or 'none',
            'postprocess': '|'.join(post) or 'none', 'candidate_count': c.get('n_candidates', '1')}


def metrics(run):
    p = f'src/runs/{run}/metrics.json'
    if not os.path.exists(p):
        return None
    m = json.load(open(p))
    if 'ts' not in m or 'ex' not in m:
        return None
    t, e = m['ts'], m['ex']
    return {'QM-EM': round(100 * t['qm_em'], 2), 'QM-EX': round(100 * e['qm_ex'], 2),
            'QM-TS': round(100 * t['qm_ts'], 2), 'IM-EM': round(100 * t.get('im_em', 0), 2),
            'IM-EX': round(100 * e.get('im_ex', 0), 2), 'IM-TS': round(100 * t.get('im_ts', 0), 2)}


cols = ['run_id', 'family', 'base_model', 'history_source', 'prompt_template', 'schema_format',
        'demos_retrieval', 'postprocess', 'candidate_count',
        'QM-EM', 'QM-EX', 'QM-TS', 'IM-EM', 'IM-EX', 'IM-TS']
rows = []
for run in sorted(glob.glob('src/runs/*/metrics.json')):
    r = os.path.basename(os.path.dirname(run))
    if r.startswith('smoke') or r == 'e042_smoke':
        continue
    m = metrics(r)
    if m is None:
        continue
    a = cfg_attrs(r)
    rows.append({'run_id': r, 'family': FAMILY.get(r, ''), 'base_model': a['base'],
                 'history_source': a['history_source'], 'prompt_template': a['prompt_template'],
                 'schema_format': a['schema_format'], 'demos_retrieval': a['demos_retrieval'],
                 'postprocess': a['postprocess'], 'candidate_count': a['candidate_count'], **m})

# manual: P4 exec-grounding ensemble (e040, official eval)
rows.append({'run_id': 'e040_P4_stack', 'family': 'P4 exec-grounding stack (DEPLOY BEST)',
             'base_model': 'Qwen3-8B (6-config ensemble)', 'history_source': 'predicted',
             'prompt_template': 'structured+think', 'schema_format': 'ddl',
             'demos_retrieval': '4-shot (mixed configs)', 'postprocess': 'R1R2+exec-consensus',
             'candidate_count': '6', 'QM-EM': 57.44, 'QM-EX': 72.57, 'QM-TS': 67.00,
             'IM-EM': 34.40, 'IM-EX': 50.90, 'IM-TS': 43.40})
# manual: Rose-SQL paper headline + user's replication (QM-TS pred-H; other cols N/A)
for rid, fam, ts in [('rose_paper_headline', 'Rose-SQL PAPER (Qwen3-8B, unreproduced)', 72.73),
                     ('rose_repro_base', "Rose repro base (user)", 59.77),
                     ('rose_repro_+RoleState', 'Rose repro +Role-State (user)', 61.68),
                     ('rose_repro_+Erki', 'Rose repro +Erki (user)', 63.26),
                     ('rose_repro_+Pi', 'Rose repro +Pi (user, MAX)', 64.17),
                     ('rose_repro_+Cctx', 'Rose repro +Cctx (user)', 64.01)]:
    rows.append({'run_id': rid, 'family': fam, 'base_model': 'Qwen3-8B', 'history_source': 'predicted',
                 'prompt_template': 'rolestate+think', 'schema_format': 'ddl',
                 'demos_retrieval': 'rolestate+transition', 'postprocess': 'n/a', 'candidate_count': '1',
                 'QM-EM': '', 'QM-EX': '', 'QM-TS': ts, 'IM-EM': '', 'IM-EX': '', 'IM-TS': ''})

with open(f'{OUT}/experiment_ledger.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in sorted(rows, key=lambda x: (-1 if x['history_source'] == 'predicted' else 1, str(x.get('QM-TS') or 0))):
        w.writerow(r)
print(f'wrote {OUT}/experiment_ledger.csv ({len(rows)} rows)')
