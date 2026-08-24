#!/usr/bin/env python3
"""e076: CAUSAL A/B of the turn-aware first-turn retrieval pool.

Design gap this fixes: e068/e069/e072 all built the dialogue history from a FIXED e017 run, so an
improved turn-0 prediction could never enter the history — the measured "turn>0 = +0.0" was true BY
CONSTRUCTION and propagation was never tested. Here each condition runs the dialogue CAUSALLY, feeding
its OWN previous responses as history, exactly like deployment. This measures the real multi-turn
effect: turn-0 gain PLUS whatever it propagates downstream (polluted-history turns score 37.1 vs 73.6
on clean history, so propagation could dominate).

A = baseline (transition demos on every turn)   B = turn-aware (turn-0 -> train first-turn pool)
Usage: DASHSCOPE_API_KEY=... PYTHONPATH=src:. python src/experiments/e076_causal/ab.py [--n 422]
"""
import argparse, json, os, sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from t2sql.genutil import ex_correct
from mtsql.gen.structured import StructuredPrompter
from mtsql.gen.parser import structured_postprocess
from mtsql.llm.dashscope_client import DashScopeClient
from mtsql.schema.value_index import build_value_map, snap_literals


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=422)
    ap.add_argument('--workers', type=int, default=5); a = ap.parse_args()
    dl = {}
    for l in open('src/runs/e017_think_qwen/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); dl.setdefault(str(t['dialog_id']), {})[t['turn_id']] = t
    dids = sorted(dl, key=int)[:a.n]
    base = dict(dataset='sparc', model='qwen3-8b', api_key='x', base_url='x', run_dir='/tmp/_e079',
                prompt_mode='structured', history_mode='response', structured_demos=True,
                component_edit=False, rolestate=False, skeleton=False, query_plan=False,
                multiplicity_rule=False, schema_mode='ddl', transition_k=6, transition_iso=False,
                transition_reasoning=False, transition_embed=False, transition_hybrid=False,
                transition_bm25=False, transition_derive=False, transition_skeleton=False,
                transition_prevq=False, transition_firstop='', transition_formbonus=0.0, proj_conv=False)
    os.makedirs('/tmp/_e079', exist_ok=True)
    pm = {'A': StructuredPrompter(SimpleNamespace(history_nothink=False, **base)),
          'B': StructuredPrompter(SimpleNamespace(history_nothink=True, **base))}
    llm = DashScopeClient(model='qwen3-8b', think=True)
    _vm = {}

    def snap(sql, db):
        if db not in _vm:
            _vm[db] = build_value_map(os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
        try:
            return snap_literals(sql, _vm[db]) or sql
        except Exception:
            return sql

    def run_dialog(did):
        turns = dl[did]; out = {}
        for cond in ('A', 'B'):
            hist, res = [], {}
            for ti in sorted(turns):
                t = turns[ti]; db, gold = t['db_id'], t['gold']
                inter = hist + [{'utterance': t['question']}]
                try:
                    resp = llm.chat(pm[cond].build(db, inter), max_tokens=4000, think=True)
                    sql = snap(structured_postprocess(
                        resp, os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite')), db)
                except Exception:
                    resp, sql = '', ''
                res[ti] = (bool(ex_correct(sql, gold, db)), not sql, sql, resp)
                hist = hist + [{'utterance': t['question'], 'query': resp}]   # CAUSAL: own output
            out[cond] = res
        return did, out

    recs = {}
    A = B = n = wB = wA = eA = eB = 0
    depth = {}
    dlgA = dlgB = 0
    done = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for did, out in ex.map(run_dialog, dids):
            done += 1
            recs[did] = {c: {ti: (v[0], v[2]) for ti, v in out[c].items()} for c in ('A', 'B')}
            okA = okB = True
            for ti in out['A']:
                aok, ae = out['A'][ti][0], out['A'][ti][1]; bok, be = out['B'][ti][0], out['B'][ti][1]
                n += 1; A += aok; B += bok; eA += ae; eB += be
                wB += (bok and not aok); wA += (aok and not bok)
                d = depth.setdefault(min(ti, 3), [0, 0, 0])
                d[0] += aok; d[1] += bok; d[2] += 1
                okA &= aok; okB &= bok
            dlgA += okA; dlgB += okB
            if done % 50 == 0:
                print(f'  {done}/{len(dids)} dialogs: A {100*A/n:.1f}  B {100*B/n:.1f}', flush=True)
    json.dump(recs, open('/tmp/_e079_recs.json', 'w'))
    chi = (wB - wA) ** 2 / max(wB + wA, 1)
    print(f'\n=== CAUSAL run: {len(dids)} dialogs / {n} turns (API) ===')
    print(f'  A think-in-history : QM-TS {100*A/n:.2f}   IM-TS {100*dlgA/len(dids):.2f}')
    print(f'  B NO-think history : QM-TS {100*B/n:.2f}   IM-TS {100*dlgB/len(dids):.2f}   (Δ QM {100*(B-A)/n:+.2f})')
    print(f'  McNemar: B-only {wB} / A-only {wA}  chi2={chi:.2f} ({"SIG" if chi > 3.84 else "n.s."})')
    print(f'  failures: A {eA} ({100*eA/n:.1f}%)  B {eB} ({100*eB/n:.1f}%)')
    for d in sorted(depth):
        x = depth[d]
        print(f'  turn{d}{"+" if d==3 else ""}: A {100*x[0]/x[2]:.1f}  B {100*x[1]/x[2]:.1f}  (n={x[2]})')
    analyze(recs)


def analyze(recs):
    treated = {'A': [0, 0], 'B': [0, 0]}   # downstream [ok, n] for dialogs whose turn0 flipped A0->B1
    ctrl = {'A': [0, 0], 'B': [0, 0]}      # dialogs whose turn0 correctness is IDENTICAL
    same_text = diff_text = 0
    for did, r in recs.items():
        if 0 not in r['A'] or 0 not in r['B']:
            continue
        a0, at = r['A'][0]; b0, bt = r['B'][0]
        same_text += (at.strip().lower() == bt.strip().lower()); diff_text += (at.strip().lower() != bt.strip().lower())
        grp = treated if (b0 and not a0) else (ctrl if a0 == b0 else None)
        if grp is None:
            continue
        for ti in r['A']:
            if ti == 0:
                continue
            grp['A'][0] += r['A'][ti][0]; grp['A'][1] += 1
            grp['B'][0] += r['B'][ti][0]; grp['B'][1] += 1
    print('\n=== CONDITIONAL PROPAGATION ANALYSIS ===')
    for nm, g in [('TREATED (turn0 fixed by B)', treated), ('CONTROL (turn0 same correctness)', ctrl)]:
        if g['A'][1]:
            print(f"  {nm}: downstream A {100*g['A'][0]/g['A'][1]:.1f}  B {100*g['B'][0]/g['B'][1]:.1f} "
                  f" (delta {100*(g['B'][0]-g['A'][0])/g['A'][1]:+.1f}, n={g['A'][1]})")
    print(f'  turn0 SQL identical in A and B: {same_text} dialogs; different: {diff_text}')


if __name__ == '__main__':
    main()
