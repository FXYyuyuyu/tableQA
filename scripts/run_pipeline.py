#!/usr/bin/env python3
"""End-to-end multi-turn pipeline: diverse structured-CoT candidates -> verifiable evidence ->
ONLINE global Viterbi decode. PREDICTED history (no teacher-forcing), official test-suite metrics.

Per turn: {each model} x {edit,rewrite,scratch} generators (each emitting an INTENT->LINKING->
PROJECTION->SQL CoT) x (temp0 + K temp>0) -> candidates. Each candidate gets a consolidated UNARY
evidence energy (execution self-consistency + schema-grounding phi_exist/domain/agg/type + CoT
reasoning<->SQL faithfulness + claim consensus). Selection is a BEAM search (width --beam): keep the
top-B partial hypotheses, each carrying its OWN committed history; every turn each hypothesis
generates its own candidates (consistent downstream) and is scored by cumulative unary + phi_trans
state-transition energy; prune to top-B. Final output = the lowest-energy full hypothesis (backward
revision via keeping the runner-up alive -> mitigates error propagation). beam=1 is single-stream
greedy-with-transition (1x gen); beam=B costs Bx generation. A myopic forward (per-turn unary argmin)
is reported alongside for comparison. PREDICTED history (no teacher-forcing); test-suite metrics.

Usage (method):
    DEEPSEEK_API_KEY=sk-... python scripts/run_pipeline.py \
      --generators edit,rewrite,scratch --beam 2 --n_dialogs 60 --k 2 \
      --models deepseek-v4-pro --keys sk-... --base_urls https://api.deepseek.com
Same-subset baseline:  --generators edit --beam 1 --k 0

Per turn: build the prompt from the history of the pipeline's OWN previous SELECTIONS (not gold,
not best-by-gold) -> sample K candidates from each model on the SAME context -> select one with the
chosen policy -> carry the selected SQL as history -> write it. Then score with the OFFICIAL
test-suite evaluator (QM = `all`, IM = `joint_all`; EX and EM).

This fixes the teacher-forced-gold flaw (F1/F2): cascade is real, so Layer 2/3 can be tested. It
also saves the full per-turn candidate TRELLIS (every candidate + source + correct + which prior was
selected) tagged `history_policy='predicted'`, which `scripts/ablate_rerank.py` consumes for the
fair 6-config ablation and the wrong-prior phi_trans diagnostic.

Generation mode (--gen_mode):
  coe = original CoE edit-chain few-shot.
  cot = structured schema-linking CoT (INTENT->LINKING->PROJECTION->SQL). This forces the
        deliberation CoE's "can be written directly" shortcut skips, and offline fixed ~43% of the
        GENUINE schema-linking errors (it cannot fix the ~40% projection/representation errors that
        are irreducible SParC annotation noise -- verified inconsistent even in train).

Selector (--history): online, closed-loop. selfcons (execution-denotation self-consistency) is the
best-validated selector; its pick is CARRIED as history (no teacher-forcing) and scored. This makes
the numbers a real end-to-end proof of the selector, not an offline re-rank of a fixed pool.

Usage (method = structured CoT + online self-consistency, test-suite EX):
    DEEPSEEK_API_KEY=sk-... python scripts/run_pipeline.py \
      --gen_mode cot --history selfcons --n_dialogs 60 --k 8 \
      --models deepseek-v4-pro --keys sk-... --base_urls https://api.deepseek.com
Baseline for the same subset: --gen_mode coe --history greedy.
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from util.example import Example
from t2sql import (llm, schema as schema_mod, dbcontent, ranking, executor, state as state_mod,
                   potentials, generators, cot_evidence, transition, evidence)
from t2sql.genutil import ex_correct

COE_LOG = 'log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'


def unary_evidence(cands, question, sch):
    """PREV-STATE-FREE consolidated unary evidence energy per candidate (lower=better). Annotates each
    cand with _ex/_state/_unary (reused by both online selection and the global Viterbi decoder).
    Combines: execution self-consistency (primary) + schema-grounding (phi_exist/domain/agg/type) +
    CoT reasoning<->SQL faithfulness + CoT claim consensus. Cross-turn terms are handled separately
    (phi_carry online, phi_trans in the global decode)."""
    sch = sch or {}
    sc = ranking.self_consistency_energy(cands)
    parses = [cot_evidence.parse_cot(c.get('response', ''), sch) for c in cands]
    cons = cot_evidence.consensus(parses)
    for i, c in enumerate(cands):
        ex = executor.run(c['sql'], c['db_id']); st = state_mod.extract(c['sql'], ex)
        f = cot_evidence.features(parses[i], st)
        e = sc[id(c)]
        if sch:
            e += 1.5 * potentials.phi_exist(st, sch) + 1.0 * potentials.phi_domain(st, c['db_id'], sch)
            e += 0.5 * potentials.phi_agg_group(st) + 0.5 * potentials.phi_type(question or '', st, ex, sch)
        e += 0.7 * ((1 - f['proj_faithful']) + (1 - f['intent_faithful']) + (1 - f['link_faithful']))
        e -= 0.2 * cons[i]['claim_consensus']
        c['_ex'] = ex; c['_state'] = st; c['_unary'] = e
    return [c['_unary'] for c in cands]


def gen_turn_candidates(interaction, sch, block, db, gold, models, keys, urls, a):
    """Generate the candidate set for ONE turn given a specific history (interaction[-1] = current
    question). Returns (cands, by_src). Called once per surviving beam hypothesis (each has its own
    history), so downstream candidates are consistent with the hypothesis they extend."""
    ctx = {'sch': sch, 'block': block, 'db': db, 'interaction': interaction}
    q = interaction[-1]['utterance']
    cands, by_src = [], {}
    for model, key, url in zip(models, keys, urls):
        for gsrc in a.generators:
            msgs = generators.build_messages(gsrc, ctx)
            outs = []
            try:
                if a.base_temp0:
                    outs += llm.sample(msgs, model, key, url, n=1, temperature=0.0, max_tokens=2000)
                if a.k > 0:
                    outs += llm.sample(msgs, model, key, url, n=a.k, temperature=a.temperature, max_tokens=2000)
            except Exception as e:
                print(f'  warn: {model}:{gsrc} failed: {str(e)[:80]}')
                outs = []
            ok, src = 0, f'{model}:{gsrc}'
            for r in outs:
                sql = generators.parse(gsrc, r)
                corr = ex_correct(sql, gold, db)
                cands.append({'sql': sql, 'source': src, 'correct': corr, 'response': r,
                              'db_id': db, 'utterance': q})
                ok += corr
                if a.value_snap:
                    ssql = dbcontent.snap_literals(sql, db, sch)
                    if ssql != sql:
                        cands.append({'sql': ssql, 'source': src + '+snap', 'response': r,
                                      'correct': ex_correct(ssql, gold, db), 'db_id': db, 'utterance': q})
            by_src[src] = f'{ok}/{len(outs)}'
    if not cands:
        cands = [{'sql': 'SELECT *', 'source': 'fallback', 'correct': False, 'db_id': db, 'utterance': q}]
    return cands, by_src


def _write_pred(path, trellis, dev, pick):
    """pick(dialog_id, turn_index, turn) -> selected candidate index."""
    with open(path, 'w', encoding='utf-8') as pf:
        for i in range(len(dev)):
            if i > 0:
                pf.write('\n')
            for k, t in enumerate(trellis[str(i)]['turns']):
                idx = pick(str(i), k, t)
                sql = t['candidates'][idx]['sql'] or 'SELECT *'
                pf.write((sql if sql.strip() else 'SELECT *') + '\n')


def parse_im(dev_txt_path):
    """Read joint_all (IM) EX/EM = last column of the first execution/exact-match lines."""
    im_ex = im_em = None
    lines = open(dev_txt_path, encoding='utf-8').read().splitlines()
    for k, ln in enumerate(lines):
        s = ln.strip()
        if im_ex is None and s.startswith('execution') and 'EXECUTION' in ''.join(lines[max(0, k-3):k]):
            toks = re.findall(r'[\d.]+', s)
            if toks:
                im_ex = float(toks[-1])
        if im_em is None and s.startswith('exact match'):
            toks = re.findall(r'[\d.]+', s)
            if toks:
                im_em = float(toks[-1])
    return im_em, im_ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--generators', default='edit,rewrite,scratch,cot',
                    help='comma list of candidate generators (edit,rewrite,scratch,cot) -- diverse '
                         'input constructions, each in its strongest form. source-tagged model:generator')
    ap.add_argument('--beam', type=int, default=2,
                    help='beam width = # hypotheses kept alive (each with its OWN committed history + '
                         'consistent downstream candidates). beam>1 embodies local!=global (keeps the '
                         'runner-up so a wrong turn can be escaped); costs beam x generation. beam=1 = '
                         'single-stream greedy-with-transition')
    ap.add_argument('--trans_w', type=float, default=1.0, help='weight of the phi_trans transition energy')
    ap.add_argument('--models', default='deepseek-v4-pro,qwen3.7-max')
    ap.add_argument('--keys', default=os.environ.get('DEEPSEEK_API_KEY', ''))
    ap.add_argument('--base_urls', default='https://api.deepseek.com')
    ap.add_argument('--k', type=int, default=8, help='diversity candidates per turn PER MODEL (temp>0)')
    ap.add_argument('--temperature', type=float, default=0.8)
    ap.add_argument('--base_temp0', action='store_true', default=True,
                    help='prepend a temp=0 argmax candidate per model (idx0 -> greedy == CoE greedy)')
    ap.add_argument('--no_base_temp0', dest='base_temp0', action='store_false')
    ap.add_argument('--full_trace_history', action='store_true', default=True,
                    help='carry the selected candidate FULL CoE response (not just SQL) as history')
    ap.add_argument('--sql_history', dest='full_trace_history', action='store_false')
    ap.add_argument('--n_dialogs', type=int, default=150)
    ap.add_argument('--schema_enrich', action='store_true', default=True)
    ap.add_argument('--no_schema_enrich', dest='schema_enrich', action='store_false')
    ap.add_argument('--value_snap', action='store_true', default=True)
    ap.add_argument('--no_value_snap', dest='value_snap', action='store_false')
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()

    models = [m.strip() for m in a.models.split(',') if m.strip()]
    keys = [k.strip() for k in a.keys.split(',')]
    urls = [u.strip() for u in a.base_urls.split(',')]
    if not (len(models) == len(keys) == len(urls)):
        sys.exit(f'--models/--keys/--base_urls must be parallel; got {len(models)}/{len(keys)}/{len(urls)}')
    a.generators = [g.strip() for g in a.generators.split(',') if g.strip()]
    bad = [g for g in a.generators if g not in generators.GENERATORS]
    if bad:
        sys.exit(f'unknown generators {bad}; choose from {generators.GENERATORS}')

    Example.configuration('sparc')
    Example.use_database_testsuite()                     # official EX uses the test-suite DBs
    dev = Example.load_dataset('sparc', 'dev')[:a.n_dialogs]
    SCH = schema_mod.load()

    gtag = '-'.join(a.generators)
    run_dir = os.path.join(COE_LOG, f'pipeline_{gtag}_b{a.beam}_n{a.n_dialogs}')
    os.makedirs(run_dir, exist_ok=True)
    trellis_path = os.path.join(run_dir, 'trellis.json')
    trellis = json.load(open(trellis_path, encoding='utf-8')) if (a.resume and os.path.exists(trellis_path)) else {}
    print(f'beam={a.beam}  generators={a.generators}  models={models}  n_dialogs={a.n_dialogs}  k/model={a.k}')

    def _has_fallback(dlg):                              # a turn whose API call failed (SELECT * fallback)
        return any(any(str(c.get('source', '')) == 'fallback' for c in t['candidates'])
                   for t in dlg['turns'])

    for i, ex in enumerate(dev):
        if str(i) in trellis and not _has_fallback(trellis[str(i)]):
            continue                                     # skip only CLEAN dialogs; re-do failed ones
        trellis.pop(str(i), None)                        # drop a contaminated dialog so it regenerates
        db = ex['database_id']
        sch = SCH.get(db, {'by_tab': {}, 'col_type': {}})
        block = dbcontent.enrich_block(db, sch) if a.schema_enrich else ''
        # ---- BEAM search: keep a.beam hypotheses, each with its OWN committed history ----
        beams = [{'inter': [], 'energy': 0.0, 'path': [], 'last_state': None}]  # start: 1 empty hypothesis
        turns = []
        for j, turn in enumerate(ex['interaction']):
            move = transition.classify(turn['utterance'])
            expansions, union, by_agg = [], [], {}        # union = all candidates generated this turn
            gen_cache = {}                                # dedup identical histories across beams
            for h in beams:
                inter = h['inter'] + [{'utterance': turn['utterance']}]
                hkey = tuple(t.get('query', '') for t in h['inter'])
                if hkey in gen_cache:
                    cands = gen_cache[hkey]
                else:
                    cands, by_src = gen_turn_candidates(inter, sch, block, db, turn['query'],
                                                        models, keys, urls, a)
                    unary_evidence(cands, turn['utterance'], sch)   # sets _unary/_state
                    gen_cache[hkey] = cands; union.extend(cands); by_agg.update(by_src)
                for c in cands:
                    te = 0.0 if h['last_state'] is None else \
                        a.trans_w * evidence.phi_trans(move, h['last_state'], c['_state'], c['sql'])
                    tot = h['energy'] + te + c['_unary']
                    ninter = inter[:-1] + [{'utterance': turn['utterance'], 'query': c['sql'] or 'SELECT *'}]
                    expansions.append((tot, {'inter': ninter, 'energy': tot,
                                             'path': h['path'] + [c], 'last_state': c['_state']}))
            expansions.sort(key=lambda x: x[0])
            beams = [e[1] for e in expansions[:a.beam]]   # prune to top-beam hypotheses
            fwd_idx = min(range(len(union)), key=lambda x: union[x]['_unary']) if union else 0
            turns.append({'turn_id': j, 'utterance': turn['utterance'], 'gold': turn['query'],
                          'forward_idx': fwd_idx, '_union': union,   # _union stripped before save
                          'candidates': [{'sql': c['sql'], 'source': c['source'], 'correct': c['correct'],
                                          'response': c.get('response', '')} for c in union]})
            print(f'[{i}-{j}] {db} beams={len(beams)} N={len(union)} by={by_agg} '
                  f'best_corr={int(beams[0]["path"][-1]["correct"])}  :: {turn["utterance"][:36]}')
        # ---- final = lowest-energy full hypothesis; map its per-turn cand to the union index ----
        if turns:
            final = beams[0]['path']
            for t in range(len(turns)):
                u = turns[t].pop('_union')
                turns[t]['selected_idx'] = next((x for x, c in enumerate(u) if c is final[t]), 0)
        trellis[str(i)] = {'db_id': db, 'turns': turns, 'history_policy': 'predicted'}
        json.dump(trellis, open(trellis_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    # ---- official test-suite QM/IM: myopic forward (unary argmin) vs the global Viterbi PATH ----
    fwd_path = os.path.join(run_dir, 'pred_forward.sql')
    _write_pred(fwd_path, trellis, dev, lambda did, k, t: t.get('forward_idx', t['selected_idx']))
    fdev = os.path.join(run_dir, 'dev_forward.txt')
    f_qm_em, f_qm_ex = Example.evaluator.accuracy(fwd_path, dev, fdev, etype='all')
    f_im_em, f_im_ex = parse_im(fdev)

    main_path = os.path.join(run_dir, 'pred.sql')        # the ACTUAL output = best beam path (selected_idx)
    _write_pred(main_path, trellis, dev, lambda did, k, t: t['selected_idx'])
    gdev = os.path.join(run_dir, 'dev.txt')
    g_qm_em, g_qm_ex = Example.evaluator.accuracy(main_path, dev, gdev, etype='all')
    g_im_em, g_im_ex = parse_im(gdev)

    print(f'\n=== OFFICIAL test-suite (gen={a.generators}, beam={a.beam}, n={a.n_dialogs}) ===')
    print(f'                      QM-EM   QM-EX   IM-EM   IM-EX')
    print(f'  forward (myopic)    {f_qm_em:.4f}  {f_qm_ex:.4f}  {str(f_im_em):>6}  {str(f_im_ex):>6}')
    print(f'  BEAM path (b={a.beam})       {g_qm_em:.4f}  {g_qm_ex:.4f}  {str(g_im_em):>6}  {str(g_im_ex):>6}   <- final output')
    print(f'  (same-subset baseline: --generators edit --beam 1 --k 0)')
    print(f'  trellis -> {trellis_path}   (feed to cot_evidence_discrim.py for weight calibration)')


if __name__ == '__main__':
    main()
