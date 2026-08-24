#!/usr/bin/env python3
"""ONLINE predicted-history selector evaluation harness for CoE-SQL (SParC / CoSQL).

Question answered: does *source-calibrated candidate selection* actually improve end-to-end
test-suite QM/IM EX/EM once the selected SQL is carried into the next turn?  The retro toolkit's
frozen-pool replay (+7pp) is only a DIAGNOSTIC upper bound: a different pick changes the history,
which changes the next turn's candidates. So each selector must GENERATE ITS OWN candidates under
ITS OWN predicted history and be scored by the official test-suite. That is what this harness does.

Selectors (each run separately, own predicted history, own trellis/trace/metrics):
  1 current_first_sample          4 source_capped_major
  2 majority_denotation           5 source_weighted_major
  3 majority_norm_sql|struct      6 source_weighted_major + value_literal_fix

Constraints honoured:
  * NO gold SQL is ever used as history at inference (predicted history only).
  * gold is used only for (a) final test-suite scoring and (b) the calibration split weights.
  * `--replay_only` scores selectors on an EXISTING frozen pool and is labelled DIAGNOSTIC; it is
    never mixed into the online table.

Online run (needs API keys):
  python scripts/calibrate_sources.py --trellis .../pipeline_greedy_n150/trellis.json \
      --cal_range 100:150 --out .../selector_eval/source_weights.json
  python scripts/selector_eval.py --eval_range 0:100 \
      --weights .../selector_eval/source_weights.json \
      --models deepseek-v4-pro,qwen3.7-max --keys K1,K2 \
      --base_urls https://api.deepseek.com,https://dashscope.aliyuncs.com/compatible-mode/v1

Diagnostic (no keys, reuses a frozen trellis -- UPPER BOUND ONLY):
  python scripts/selector_eval.py --replay_only \
      --trellis .../pipeline_greedy_n150/trellis_ts.json \
      --weights .../selector_eval/source_weights.json
"""
import argparse
import json
import os
import re
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from t2sql import selectors, valuefix

COE_LOG = 'log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'
DEFAULT_SELECTORS = ["current_first_sample", "majority_denotation", "majority_norm_sql",
                     "source_capped_major", "source_weighted_major",
                     "source_weighted_major__valuefix"]


# --------------------------------------------------------------------------- #
# small helpers copied from run_pipeline (kept local to avoid importing its CLI main)
# --------------------------------------------------------------------------- #
def build_args(model, api_key, base_url):
    return SimpleNamespace(dataset='sparc', api_doc=False, pf='eot', content=3, dca=False,
                           db=4, shot_per_db=4, static=16, coe=True, seed=42,
                           gpt=model, api_key=api_key, base_url=base_url, log_path=COE_LOG)


def inject_enrich(messages, block):
    if not block:
        return messages
    for m in reversed(messages):
        if 'Database schema:' in m.get('content', ''):
            m['content'] += '\n' + block
            break
    return messages


def parse_im(dev_txt_path):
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


def in_range(did, rng, ids):
    if ids is not None:
        return int(did) in ids
    if rng is not None:
        return rng[0] <= int(did) < rng[1]
    return True


def load_weights(path):
    if not path or not os.path.exists(path):
        return {}, 0.5
    w = json.load(open(path, encoding='utf-8'))
    ov = w.get('overall', w)
    default = (sum(ov.values()) / len(ov)) if ov else 0.5
    return ov, default


def make_ctx(source_weight, default_weight, cap):
    return {"source_weight": source_weight, "default_weight": default_weight, "cap": cap}


# --------------------------------------------------------------------------- #
# DIAGNOSTIC replay (no regeneration, frozen pool) -- UPPER BOUND ONLY
# --------------------------------------------------------------------------- #
def replay_all(trellis, ctx, sel_names, eval_rng, eval_ids):
    """Score each selector on the FROZEN pool using the retrospective `correct` labels.

    NOTE on the value-fix selector: offline we do NOT recompute EX for the fixed literal. The frozen
    `correct` labels came from the OFFICIAL test-suite (many augmented DBs); a single-DB executor
    proxy is far more lenient and would inflate the value-fix row via backend mismatch. So offline we
    report the value-fix selection (== source_weighted pick, frozen label) plus `n_value_fixed` (how
    many emitted literals it normalized). The actual EX gain is measured ONLY in the online run."""
    rows = {}
    for name in sel_names:
        fn = selectors.SELECTORS[name]
        apply_fix = name in selectors.APPLY_VALUEFIX
        qm_ok = qm_n = 0
        im_ok = im_n = 0
        n_value_fixed = 0
        for did, dlg in trellis.items():
            if not in_range(did, eval_rng, eval_ids):
                continue
            db = dlg['db_id']
            dlg_all = True
            for t in dlg['turns']:
                cands = [dict(c, db_id=db, utterance=t['utterance']) for c in t['candidates']]
                idx = fn(cands, ctx)
                correct = bool(cands[idx]['correct'])            # frozen official-test-suite label
                if apply_fix and valuefix.value_literal_fix(cands[idx]['sql'], db, None) != cands[idx]['sql']:
                    n_value_fixed += 1                            # literal normalized; EX delta = online-only
                qm_ok += int(correct); qm_n += 1
                dlg_all = dlg_all and correct
            im_ok += int(dlg_all); im_n += 1
        rows[name] = {"QM_EX_diag": qm_ok / max(1, qm_n), "IM_EX_diag": im_ok / max(1, im_n),
                      "n_turns": qm_n, "n_dialogs": im_n}
        if apply_fix:
            rows[name]["n_value_fixed"] = n_value_fixed
            rows[name]["value_fix_ex_delta"] = "ONLINE-ONLY (offline proxy omitted to avoid inflation)"
    return rows


# --------------------------------------------------------------------------- #
# ONLINE generation + selection under each selector's OWN predicted history
# --------------------------------------------------------------------------- #
def run_online(a, sel_names):
    from util.prompt import PromptMaker
    from util.example import Example
    from t2sql import llm, schema as schema_mod, dbcontent
    from t2sql.genutil import postprocess, ex_correct

    models = [m.strip() for m in a.models.split(',') if m.strip()]
    keys = [k.strip() for k in a.keys.split(',')]
    urls = [u.strip() for u in a.base_urls.split(',')]
    if not (len(models) == len(keys) == len(urls)):
        sys.exit(f'--models/--keys/--base_urls must be parallel; got {len(models)}/{len(keys)}/{len(urls)}')

    source_weight, default_weight = load_weights(a.weights)
    ctx = make_ctx(source_weight, default_weight, a.cap)
    eval_rng = tuple(int(x) for x in a.eval_range.split(':')) if a.eval_range else None
    eval_ids = set(int(x) for x in a.eval_ids.split(',')) if a.eval_ids else None

    Example.configuration('sparc')
    Example.use_database_testsuite()
    train = Example.load_dataset('sparc', 'train')
    full_dev = Example.load_dataset('sparc', 'dev')
    dev = [ex for i, ex in enumerate(full_dev) if in_range(i, eval_rng, eval_ids)][:a.n_dialogs]
    args = build_args(models[0], keys[0], urls[0])
    pm = PromptMaker(args)
    shots = pm.get_static_shots(train, args)
    SCH = schema_mod.load()

    base_dir = os.path.join(COE_LOG, 'selector_eval')
    os.makedirs(base_dir, exist_ok=True)
    summary = {}

    for name in sel_names:
        fn = selectors.SELECTORS[name]
        apply_fix = name in selectors.APPLY_VALUEFIX
        run_dir = os.path.join(base_dir, f'{name}_n{len(dev)}')
        os.makedirs(run_dir, exist_ok=True)
        trellis = (json.load(open(os.path.join(run_dir, 'trellis.json'), encoding='utf-8'))
                   if a.resume and os.path.exists(os.path.join(run_dir, 'trellis.json')) else {})
        trace_f = open(os.path.join(run_dir, 'turn_trace.jsonl'), 'w', encoding='utf-8')
        print(f'\n########## SELECTOR: {name}  (history=predicted, own generation) ##########')

        for i, ex in enumerate(dev):
            if str(i) in trellis:
                continue
            db = ex['database_id']
            sch = SCH.get(db, {'by_tab': {}, 'col_type': {}})
            block = dbcontent.enrich_block(db, sch) if a.schema_enrich else ''
            interaction, turns = [], []
            for j, turn in enumerate(ex['interaction']):
                interaction.append({'utterance': turn['utterance']})
                prompt = inject_enrich(pm.get_prompt(args, db, interaction, shots), block)
                cands, by_src = [], {}
                for model, key, url in zip(models, keys, urls):
                    outs = []
                    try:
                        if a.base_temp0:
                            outs += llm.sample(prompt, model, key, url, n=1, temperature=0.0, max_tokens=2000)
                        outs += llm.sample(prompt, model, key, url, n=a.k, temperature=a.temperature, max_tokens=2000)
                    except Exception as e:
                        print(f'  warn: {model} failed on {i}-{j}: {str(e)[:80]}')
                        outs = []
                    ok = 0
                    for r in outs:
                        sql = postprocess(r)
                        corr = ex_correct(sql, turn['query'], db)
                        cands.append({'sql': sql, 'source': model, 'correct': corr, 'response': r,
                                      'db_id': db, 'utterance': turn['utterance']})
                        ok += corr
                        if a.value_snap:
                            ssql = dbcontent.snap_literals(sql, db, sch)
                            if ssql != sql:
                                cands.append({'sql': ssql, 'source': model + '+snap', 'response': r,
                                              'correct': ex_correct(ssql, turn['query'], db),
                                              'db_id': db, 'utterance': turn['utterance']})
                    by_src[model] = f'{ok}/{len(outs)}'
                if not cands:
                    cands = [{'sql': 'SELECT *', 'source': 'fallback', 'correct': False,
                              'response': None, 'db_id': db, 'utterance': turn['utterance']}]

                sel = fn(cands, ctx)
                picked_sql = cands[sel]['sql'] or 'SELECT *'
                emitted_sql = picked_sql
                value_fixed = False
                if apply_fix:
                    emitted_sql = valuefix.value_literal_fix(picked_sql, db, sch) or picked_sql
                    value_fixed = emitted_sql != picked_sql
                # predicted history: same FORMAT for every selector (full CoE response of the pick),
                # so selectors differ ONLY in which candidate is carried -- not in history format.
                interaction[-1]['query'] = (cands[sel].get('response') if a.full_trace_history else None) or emitted_sql

                emit_correct = ex_correct(emitted_sql, turn['query'], db) if value_fixed else bool(cands[sel]['correct'])
                turns.append({'turn_id': j, 'utterance': turn['utterance'], 'gold': turn['query'],
                              'selected_idx': sel, 'emitted_sql': emitted_sql,
                              'candidates': [{'sql': c['sql'], 'source': c['source'], 'correct': c['correct']}
                                             for c in cands]})
                trace_f.write(json.dumps({
                    'dialog_id': i, 'turn_id': j, 'db_id': db, 'utterance': turn['utterance'],
                    'gold': turn['query'], 'n_candidates': len(cands), 'by_source': by_src,
                    'selected_idx': sel, 'selected_source': cands[sel]['source'],
                    'selected_sql': picked_sql, 'emitted_sql': emitted_sql,
                    'value_fixed': value_fixed, 'emit_correct': emit_correct,
                }, ensure_ascii=False) + '\n')
                trace_f.flush()
                print(f'[{name}][{i}-{j}] {db} N={len(cands)} {by_src} sel#{sel}'
                      f'{"(fixed)" if value_fixed else ""} corr={int(emit_correct)} :: {turn["utterance"][:36]}')
            trellis[str(i)] = {'db_id': db, 'turns': turns,
                               'history_policy': 'predicted', 'selector': name}
            json.dump(trellis, open(os.path.join(run_dir, 'trellis.json'), 'w', encoding='utf-8'),
                      ensure_ascii=False, indent=2)
        trace_f.close()

        # official test-suite scoring on the EMITTED sql (value-fixed for selector 6)
        pred_path = os.path.join(run_dir, 'pred.sql')
        with open(pred_path, 'w', encoding='utf-8') as pf:
            for i in range(len(dev)):
                if i > 0:
                    pf.write('\n')
                for t in trellis[str(i)]['turns']:
                    s = (t.get('emitted_sql') or t['candidates'][t['selected_idx']]['sql'] or 'SELECT *')
                    pf.write((s if s.strip() else 'SELECT *') + '\n')
        dev_txt = os.path.join(run_dir, 'dev.txt')
        qm_em, qm_ex = Example.evaluator.accuracy(pred_path, dev, dev_txt, etype='all')
        im_em, im_ex = parse_im(dev_txt)
        metrics = {'selector': name, 'mode': 'online_predicted_history',
                   'history_format': 'full_coe_response' if a.full_trace_history else 'sql_only',
                   'n_dialogs': len(dev), 'QM_EM': qm_em, 'QM_EX': qm_ex,
                   'IM_EM': im_em, 'IM_EX': im_ex, 'value_fix_applied': apply_fix,
                   'source_weights': source_weight, 'weights_path': a.weights,
                   'eval_range': a.eval_range, 'eval_ids': a.eval_ids,
                   'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')}
        json.dump(metrics, open(os.path.join(run_dir, 'metrics.json'), 'w', encoding='utf-8'),
                  ensure_ascii=False, indent=2)
        summary[name] = metrics
        print(f'=== ONLINE {name}: QM EM/EX {qm_em:.4f}/{qm_ex:.4f}  IM EM/EX {im_em}/{im_ex} ===')

    write_comparison(os.path.join(base_dir, 'comparison.md'),
                     os.path.join(base_dir, 'comparison.csv'), summary, ctx)
    print(f'\nwrote comparison -> {base_dir}/comparison.md')


# --------------------------------------------------------------------------- #
def write_comparison(md_path, csv_path, summary, ctx):
    import csv
    order = [n for n in DEFAULT_SELECTORS if n in summary] + \
            [n for n in summary if n not in DEFAULT_SELECTORS]
    base = summary.get('current_first_sample', {}).get('QM_EX')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['selector', 'n_dialogs', 'QM_EM', 'QM_EX', 'IM_EM', 'IM_EX', 'dQM_EX_vs_first_pp'])
        for n in order:
            m = summary[n]
            d = (m['QM_EX'] - base) * 100 if (base is not None and m['QM_EX'] is not None) else ''
            w.writerow([n, m['n_dialogs'], m['QM_EM'], m['QM_EX'], m['IM_EM'], m['IM_EX'],
                        round(d, 2) if d != '' else ''])
    L = ["# ONLINE 选择器评测（预测历史，官方 test-suite）", "",
         "> 每个 selector **各自重新生成候选**（在其自身的预测历史下），无 teacher-forcing；",
         "> gold 仅用于最终打分与校准权重。以下为**在线结果**（非 frozen-pool 诊断）。", "",
         f"source_weight（校准所得）：{ {k: round(v,3) for k,v in ctx['source_weight'].items()} }", "",
         "| selector | QM EM | QM EX | IM EM | IM EX | ΔQM-EX vs first |",
         "|---|---|---|---|---|---|"]
    for n in order:
        m = summary[n]
        d = f"{(m['QM_EX']-base)*100:+.2f}pp" if (base is not None and m['QM_EX'] is not None) else "-"
        L.append(f"| {n} | {m['QM_EM']:.4f} | **{m['QM_EX']:.4f}** | {m['IM_EM']} | {m['IM_EX']} | {d} |")
    open(md_path, 'w', encoding='utf-8').write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--selectors', default=','.join(DEFAULT_SELECTORS),
                    help='comma list; available: ' + ','.join(selectors.SELECTORS))
    ap.add_argument('--weights', default=os.path.join(COE_LOG, 'selector_eval', 'source_weights.json'))
    ap.add_argument('--cap', type=int, default=2, help='per-source vote cap for source_capped_major')
    # eval / calibration split (disjoint!)
    ap.add_argument('--eval_range', default=None, help="eval dialog id range 'lo:hi' (hi excl)")
    ap.add_argument('--eval_ids', default=None, help='comma-separated eval dialog ids')
    ap.add_argument('--n_dialogs', type=int, default=10 ** 9)
    # online generation params (mirror run_pipeline)
    ap.add_argument('--models', default='deepseek-v4-pro,qwen3.7-max')
    ap.add_argument('--keys', default=os.environ.get('DEEPSEEK_API_KEY', ''))
    ap.add_argument('--base_urls', default='https://api.deepseek.com')
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--temperature', type=float, default=0.8)
    ap.add_argument('--base_temp0', action='store_true', default=True)
    ap.add_argument('--no_base_temp0', dest='base_temp0', action='store_false')
    ap.add_argument('--full_trace_history', action='store_true', default=True)
    ap.add_argument('--sql_history', dest='full_trace_history', action='store_false')
    ap.add_argument('--schema_enrich', action='store_true', default=True)
    ap.add_argument('--no_schema_enrich', dest='schema_enrich', action='store_false')
    ap.add_argument('--value_snap', action='store_true', default=True)
    ap.add_argument('--no_value_snap', dest='value_snap', action='store_false')
    ap.add_argument('--resume', action='store_true')
    # diagnostic replay
    ap.add_argument('--replay_only', action='store_true',
                    help='DIAGNOSTIC: score selectors on a frozen --trellis, no regeneration')
    ap.add_argument('--trellis', default=None, help='frozen trellis for --replay_only')
    a = ap.parse_args()

    sel_names = [s.strip() for s in a.selectors.split(',') if s.strip()]
    for s in sel_names:
        if s not in selectors.SELECTORS:
            sys.exit(f'unknown selector {s!r}; available: {list(selectors.SELECTORS)}')

    if a.replay_only:
        if not a.trellis:
            sys.exit('--replay_only needs --trellis')
        trellis = json.load(open(a.trellis, encoding='utf-8'))
        sw, dw = load_weights(a.weights)
        ctx = make_ctx(sw, dw, a.cap)
        rng = tuple(int(x) for x in a.eval_range.split(':')) if a.eval_range else None
        ids = set(int(x) for x in a.eval_ids.split(',')) if a.eval_ids else None
        rows = replay_all(trellis, ctx, sel_names, rng, ids)
        print('\n=== DIAGNOSTIC frozen-pool replay (UPPER BOUND, NOT online) ===')
        base = rows.get('current_first_sample', {}).get('QM_EX_diag')
        print(f'{"selector":28s} QM_EX_diag  IM_EX_diag   dQM_pp')
        for n in sel_names:
            r = rows[n]
            d = (r['QM_EX_diag'] - base) * 100 if base is not None else 0
            print(f'{n:28s} {r["QM_EX_diag"]:.4f}     {r["IM_EX_diag"]:.4f}     {d:+.2f}')
        out = os.path.join(os.path.dirname(a.trellis), 'selector_replay_diag.json')
        json.dump({'DIAGNOSTIC': True, 'note': 'frozen-pool upper bound, NOT online results',
                   'rows': rows}, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
        print('wrote', out)
        return

    run_online(a, sel_names)


if __name__ == '__main__':
    main()
