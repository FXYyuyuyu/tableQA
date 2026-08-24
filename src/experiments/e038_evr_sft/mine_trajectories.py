#!/usr/bin/env python3
"""e038 Stage A2: mine Execution-Verified Recovery trajectories (STRICT, audited version).

Hard invariants (user audit 2026-07-23), enforced by construction:
  * STRICT gold isolation. Two disjoint signals:
      - offline_filter_label = correctness vs gold. Used ONLY to decide which turns become which
        family and to keep/drop. NEVER appears in what the model reads.
      - online_verify_output = deterministic verdict from execution + FK/domain + question-intent,
        computed WITHOUT gold. This is the only verify text the model sees. Reproducible at
        inference.
    A trajectory is kept ONLY when the online signal alone justifies its shape:
      T1  keep iff  gold_correct AND verify(propose)=PASS   -> propose -> verify(PASS) -> finalize
      T2  keep iff  gold_wrong  AND verify(propose)=FAIL    -> propose -> verify(FAIL)
                                                               -> correct(GOLD) -> verify(PASS) -> finalize
    DISCARDED (cannot be online-justified, would be an implicit gold oracle):
      gold_wrong  AND verify=PASS   (interpretation error external evidence can't see)
      gold_correct AND verify=FAIL  (verifier FALSE POSITIVE -> would teach breaking a correct SQL)
  * STATE CONSISTENCY. propose, history and correct(=GOLD) are all anchored to ONE branch's real
    polluted rollout for that turn. correct = GOLD SQL (the SFT label, valid under any history),
    NOT another branch's SQL (that was produced under a different history). state_hash recorded.
  * The projection-intent rules are induced from convention, use only (question, candidate SQL),
    never gold columns / dev labels / instance rules.

Also emits the full pre-training AUDIT report (scale, families, unique states, per-branch, dedup,
T2 buckets, and VERIFIER PRECISION = P(gold-wrong | verify=FAIL) overall and per component).

Usage: PYTHONPATH=src:. python src/experiments/e038_evr_sft/mine_trajectories.py [--no-intent]
Output: data/evr_trajectories.jsonl (+ data/audit.json)
"""
import argparse
import hashlib
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e024_error_mining'))

from mine import main_db_correct
from mtsql.gen.parser import structured_postprocess
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
from t2sql import executor

POOL = ['e024_train_mining', 'e031_e014_train', 'e038a_train_e008a',
        'e038b_train_e020', 'e038c_train_e005']
OUTDIR = 'src/experiments/e038_evr_sft/data'


def load(run):
    d = {}
    p = f'src/runs/{run}/traces.jsonl'
    if not os.path.exists(p):
        return d
    for l in open(p, encoding='utf-8'):
        t = json.loads(l)
        d[(t['dialog_id'], t['turn_id'])] = t
    return d


def raw_sql(t):
    try:
        return structured_postprocess(t.get('response') or '', '')
    except Exception:
        return ''


def obs_text(sql, db):
    ex = executor.run(sql, db)
    if ex.status != 'ok':
        return f'EXECUTION ERROR: {(ex.error or "failed")[:120]}', 'error'
    rows = list(ex.rows)[:3]
    head = ' | '.join(ex.columns[:6])
    body = '\n'.join(' | '.join(str(v)[:24] for v in r[:6]) for r in rows)
    return (f'ok, {ex.n_rows} row(s). columns: {head}\n{body if body else "(no rows)"}',
            'empty' if ex.n_rows == 0 else 'ok')


_WHOLE = re.compile(r'\b(what|which|show|list|find|give|display) (are |is )?(all |the )?')
_ATTR = re.compile(r'\b(name|id|number|age|date|price|code|title|year|type|address|phone|salary|'
                   r'population|capacity|score|rating|amount|count|average|total|maximum|minimum)s?\b')
_COUNTQ = re.compile(r'\b(how many|number of|count of|total number)\b')


def intent_violation(question, sql):
    """External intent check from the QUESTION ONLY (no gold, no dev labels). Convention induced,
    frozen. Returns a reason string if the projection/aggregate contradicts the question, else None."""
    from mtsql.state import sql_state as S
    st = S.extract(sql)
    if not st.parsed:
        return None
    q = question.lower()
    if _COUNTQ.search(q) and st.agg != 'count':
        return "the question asks 'how many' (a count) but the SQL does not return COUNT"
    if st.agg == 'count' and not _COUNTQ.search(q):
        return "the SQL returns a COUNT but the question does not ask for a quantity"
    names_attr = bool(_ATTR.search(q))
    whole = bool(_WHOLE.search(q)) and not names_attr
    if whole and not st.sel_star and not st.agg:
        return "the question asks for whole entities but the SQL selects specific columns, not *"
    if names_attr and st.sel_star:
        return "the question names specific attributes but the SQL selects * (all columns)"
    return None


def online_verify(sql, db, question, use_intent=True):
    """ONLINE verdict — NO GOLD. execution + FK-support + value-domain + (optional) question-intent.
    Returns (verdict_bool_PASS, text, components_that_fired)."""
    from mtsql.repair import Repairer
    if not hasattr(online_verify, '_rep'):
        online_verify._rep = Repairer('sparc')
    ex = executor.run(sql, db)
    status = 'error' if ex.status != 'ok' else ('empty' if ex.n_rows == 0 else 'ok')
    ev, comps = [], []
    if status == 'error':
        ev.append('execution failed'); comps.append('exec')
    elif status == 'empty':
        ev.append('result is empty — suspicious unless the question implies none'); comps.append('empty')
    _, info = online_verify._rep.repair(sql, db)
    if info['r1']:
        ev.append('a join is outside the FK support set'); comps.append('fk')
    if info['r2']:
        ev.append('a literal value is not found in its column domain'); comps.append('domain')
    if use_intent:
        iv = intent_violation(question, sql)
        if iv:
            ev.append(iv); comps.append('intent')
    if ev:
        return False, 'FAIL: ' + '; '.join(ev), comps
    return True, 'PASS: executes, joins on FK edges, values in domain, matches question intent', []


def shash(*parts):
    return hashlib.sha1('||'.join(parts).encode('utf-8')).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-intent', action='store_true', help='ablation: execution-only verifier')
    a = ap.parse_args()
    use_intent = not a.no_intent
    os.makedirs(OUTDIR, exist_ok=True)
    out_path = os.path.join(OUTDIR, f'evr_trajectories{"_execonly" if a.no_intent else ""}.jsonl')

    data = {r: load(r) for r in POOL}
    avail = [r for r in POOL if data[r]]
    keys = sorted(set().union(*[set(d) for d in data.values()]), key=lambda k: (int(k[0]), k[1]))

    cfg = RunConfig.from_yaml('src/configs/e017_think_qwen.yaml')
    cfg.run_name = 'e038_mine'
    os.makedirs(cfg.run_dir, exist_ok=True)
    prompter = make_prompter(cfg)

    def hist_of(run, k):
        h = []
        for j in range(k[1]):
            pt = data[run].get((k[0], j))
            if pt is None:
                return None
            resp = re.sub(r'(?is)<think>.*?</think>\s*', '', pt.get('response') or '').strip()
            h.append({'utterance': pt['question'], 'query': resp})
        return h

    # ---- precision audit: over EVERY (branch,turn) proposal, compare online verdict vs gold ----
    prec = {'fail_total': 0, 'fail_and_goldwrong': 0}
    comp_prec = defaultdict(lambda: {'fail': 0, 'goldwrong': 0})
    fam_raw = defaultdict(int)      # coherent samples by family
    disc = defaultdict(int)         # discarded reasons
    seen_state = set()
    per_branch = defaultdict(int)
    t2_bucket = defaultdict(lambda: {'states': set(), 'goldwrong': 0, 'n': 0})
    samples = []

    for k in keys:
        branches = [r for r in avail if k in data[r] and raw_sql(data[r][k])]
        if not branches:
            continue
        db = data[branches[0]][k]['db_id']
        q = data[branches[0]][k]['question']
        gold = data[branches[0]][k]['gold']
        for r in branches:
            t = data[r][k]
            rs = raw_sql(t)
            gold_correct = bool(main_db_correct(rs, gold, db))          # OFFLINE filter label
            pas, vtext, comps = online_verify(rs, db, q, use_intent)     # ONLINE, no gold
            # precision bookkeeping
            if not pas:
                prec['fail_total'] += 1
                prec['fail_and_goldwrong'] += (not gold_correct)
                for c in comps:
                    comp_prec[c]['fail'] += 1
                    comp_prec[c]['goldwrong'] += (not gold_correct)
            # family assignment — ONLY online-justified shapes kept
            hist = hist_of(r, k)
            if hist is None:
                continue
            state_hash = shash(r, str(k), q, json.dumps([x['query'] for x in hist]))
            if gold_correct and pas:                                    # T1 clean
                if state_hash in seen_state:
                    disc['dup_state'] += 1; continue
                o1, _ = obs_text(rs, db)
                traj = f'<propose>{rs}</propose>\n<observation>{o1}</observation>\n<verify>{vtext}</verify>\nSQL: {rs}'
                fam = 'T3_polluted' if k[1] > 0 and not main_db_correct(
                    data[r].get((k[0], k[1]-1), {}).get('pred_sql', ''), gold, db) else 'T1_clean'
                samples.append({'messages': prompter.build(db, hist + [{'utterance': q}]) +
                                [{'role': 'assistant', 'content': traj}],
                                'family': fam, 'db_id': db, 'state_hash': state_hash,
                                'history_source': r, 'verify': 'PASS'})
                fam_raw[fam] += 1; per_branch[r] += 1; seen_state.add(state_hash)
            elif (not gold_correct) and (not pas):                      # T2 recovery (coherent)
                bucket = comps[0] if comps else 'other'
                bucket = 'projection' if 'intent' in comps else (
                    'execution' if ('exec' in comps or 'empty' in comps) else
                    'fk_domain' if ('fk' in comps or 'domain' in comps) else 'other')
                t2_bucket[bucket]['states'].add(state_hash); t2_bucket[bucket]['n'] += 1
                t2_bucket[bucket]['goldwrong'] += 1
                if state_hash in seen_state:
                    disc['dup_state'] += 1; continue
                # correct target = GOLD (state-consistent, the SFT label)
                og, _sg = obs_text(gold, db)
                vg_pass, vg_text, _vc = online_verify(gold, db, q, use_intent)
                o1, _ = obs_text(rs, db)
                gverify = 'PASS: matches question intent, executes' if vg_pass else vg_text
                traj = (f'<propose>{rs}</propose>\n<observation>{o1}</observation>\n<verify>{vtext}</verify>\n'
                        f'<correct>{gold}</correct>\n<observation>{og}</observation>\n'
                        f'<verify>{gverify}</verify>\nSQL: {gold}')
                samples.append({'messages': prompter.build(db, hist + [{'utterance': q}]) +
                                [{'role': 'assistant', 'content': traj}],
                                'family': 'T2_recovery', 'bucket': bucket, 'db_id': db,
                                'state_hash': state_hash, 'history_source': r, 'verify': 'FAIL'})
                fam_raw['T2_recovery'] += 1; per_branch[r] += 1; seen_state.add(state_hash)
            elif (not gold_correct) and pas:
                disc['wrong_but_verify_PASS(unseeable)'] += 1
            else:  # gold_correct and not pas  -> FALSE POSITIVE
                disc['correct_but_verify_FAIL(false_positive)'] += 1

    with open(out_path, 'w', encoding='utf-8') as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + '\n')

    audit = {
        'pool': {r: len(data[r]) for r in POOL},
        'kept_by_family': dict(fam_raw),
        'total_kept': len(samples),
        'unique_states': len(seen_state),
        'per_branch_contribution': dict(per_branch),
        'discarded': dict(disc),
        'verifier_precision_overall': (prec['fail_and_goldwrong'] / prec['fail_total']
                                       if prec['fail_total'] else None),
        'verifier_fail_total': prec['fail_total'],
        'verifier_precision_by_component': {
            c: {'precision': v['goldwrong'] / v['fail'] if v['fail'] else None, 'fires': v['fail']}
            for c, v in comp_prec.items()},
        't2_buckets': {b: {'unique_states': len(v['states']), 'n': v['n']}
                       for b, v in t2_bucket.items()},
        'use_intent': use_intent,
    }
    json.dump(audit, open(os.path.join(OUTDIR, f'audit{"_execonly" if a.no_intent else ""}.json'),
                          'w'), indent=2)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
