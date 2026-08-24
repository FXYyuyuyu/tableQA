#!/usr/bin/env python3
"""e078: STACK-LEVEL A/B of the turn-aware first-turn retrieval, architecture X (independent causal
chains + per-turn post-hoc exec-consensus) — i.e. exactly the deployed 70.49 architecture.

Candidates (the fair single-8B stack, ds7b/e014 dropped):
  retrieval-using (affected by turn-aware): e055 k6 | e054 k4 | e056 k8 | e057 embed | e020 iso+reason
  not retrieval-using (identical in both conditions, run ONCE and shared): e005 | e007 | NL-only
Each candidate is an independent causal chain (history = its OWN previous response), matching the
runner. Per turn: R1/R2 repair each candidate, then execution-consensus -> the emitted answer.
Reports ALL-TURN QM-TS and IM-TS for both conditions.

Usage: DASHSCOPE_API_KEY=... PYTHONPATH=src:. python src/experiments/e078_stack/stack_ab.py [--n 200]
"""
import argparse, json, os, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src', 'experiments', 'e043_cascade'))
from t2sql.genutil import ex_correct
from t2sql import executor
from compose_m2_p4 import repair
from mtsql.gen.structured import StructuredPrompter
from mtsql.gen.parser import structured_postprocess
from mtsql.llm.dashscope_client import DashScopeClient
from mtsql.schema.value_index import build_value_map, snap_literals

BASE = dict(dataset='sparc', model='qwen3-8b', api_key='x', base_url='x', run_dir='/tmp/_e080',
            prompt_mode='structured', structured_demos=True, component_edit=False, rolestate=False,
            skeleton=False, query_plan=False, schema_mode='ddl', transition_iso=False,
            transition_reasoning=False, transition_embed=False, transition_hybrid=False,
            transition_bm25=False, transition_derive=False, transition_skeleton=False,
            transition_prevq=False, transition_firstop='', transition_formbonus=0.0, proj_conv=False)
# name -> (overrides, uses_retrieval, think, max_tokens)
CANDS = {
    'e055': (dict(transition_k=6, history_mode='response', multiplicity_rule=False), True, True, 4000),
    'e054': (dict(transition_k=4, history_mode='response', multiplicity_rule=False), True, True, 4000),
    'e056': (dict(transition_k=8, history_mode='response', multiplicity_rule=False), True, True, 4000),
    'e057': (dict(transition_k=6, transition_embed=True, history_mode='response', multiplicity_rule=False), True, True, 4000),
    'e020': (dict(transition_k=2, transition_iso=True, transition_reasoning=True, history_mode='response', multiplicity_rule=False), True, True, 4000),
    'e005': (dict(transition_k=0, history_mode='response', multiplicity_rule=False), False, False, 2000),
    'e007': (dict(transition_k=0, history_mode='response', multiplicity_rule=True), False, False, 2000),
    'NL':   (dict(transition_k=0, history_mode='nl_only', multiplicity_rule=False), False, True, 4000),
}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--workers', type=int, default=5); a = ap.parse_args()
    dl = {}
    for l in open('src/runs/e017_think_qwen/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); dl.setdefault(str(t['dialog_id']), {})[t['turn_id']] = t
    dids = sorted(dl, key=int)[:a.n]
    STORE = '/tmp/_e080_results.json'
    done_store = json.load(open(STORE)) if os.path.exists(STORE) else {}
    dids = [d for d in dids if d not in done_store]
    print(f'resume: {len(done_store)} dialogs already done, {len(dids)} remaining', flush=True)
    os.makedirs('/tmp/_e080', exist_ok=True)
    pm = {}
    for nm, (ov, uses, think, mt) in CANDS.items():
        for ta in (False, True):        # every candidate carries history -> all are affected
            cfg = dict(BASE); cfg.update(ov); cfg['transition_turnaware'] = False
            cfg['history_nothink'] = ta
            pm[(nm, ta)] = StructuredPrompter(SimpleNamespace(**cfg))
    llm = DashScopeClient(model='qwen3-8b', think=True, retries=6, backoff=3)
    _vm = {}

    def snap(sql, db):
        if db not in _vm:
            _vm[db] = build_value_map(os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
        try:
            return snap_literals(sql, _vm[db]) or sql
        except Exception:
            return sql

    _RCACHE = {}

    def rep_c(sql, db):
        k = (sql, db)
        if k not in _RCACHE:
            _RCACHE[k] = repair(sql, db)
        return _RCACHE[k]

    _SCACHE = {}

    def sig(s, db):
        k = (s, db)
        if k in _SCACHE:
            return _SCACHE[k]
        _SCACHE[k] = _sig_raw(s, db)
        return _SCACHE[k]

    def _sig_raw(s, db):
        r = executor.run(s or '', db)
        return (tuple(sorted(r.rows)), len(r.columns)) if (r.status == 'ok' and r.n_rows > 0) else None

    def consensus(pool, db):
        g = defaultdict(list)
        for i, s in enumerate(pool):
            x = sig(s, db)
            if x is not None:
                g[x].append(i)
        if g:
            return pool[min(g[max(g, key=lambda z: (len(g[z]), -min(g[z])))])]
        return pool[0] if pool else ''

    fails = [0]; calls = [0]

    def run_dialog(did):
        turns = dl[did]
        hist = {k: [] for k in pm}                    # per (cand, turnaware) chain history
        picks = {False: {}, True: {}}
        for ti in sorted(turns):
            t = turns[ti]; db, gold = t['db_id'], t['gold']
            def one_chain(key):
                nm, ta = key
                _, uses, think, mt = CANDS[nm]
                inter = hist[key] + [{'utterance': t['question']}]
                try:
                    resp = llm.chat(pm[key].build(db, inter), max_tokens=mt, think=think)
                    sql = snap(structured_postprocess(resp, os.path.join(
                        'data', 'sparc', 'database-testsuite', db, db + '.sqlite')), db)
                except Exception:
                    resp, sql = '', ''
                return key, sql, inter[:-1] + [{'utterance': t['question'], 'query': resp}]

            sqls = {}
            with ThreadPoolExecutor(max_workers=len(pm)) as cex:
                for key, sql, newhist in cex.map(one_chain, list(pm)):
                    sqls[key] = sql; hist[key] = newhist
                    if not sql:
                        fails[0] += 1
                    calls[0] += 1
            for cond in (False, True):
                pool = []
                for nm, (_, uses, _, _) in CANDS.items():
                    key = (nm, cond)
                    s = sqls.get(key)
                    if s:
                        pool.append(rep_c(s, db))
                sel = consensus(pool, db)
                picks[cond][ti] = {'ok': bool(ex_correct(sel, gold, db)), 'sql': sel,
                                   'cands': {nm: sqls.get((nm, cond), '') for nm, _ in CANDS.items()}}
        return did, picks

    A = B = n = wB = wA = 0
    dA = dB = 0
    depth = defaultdict(lambda: [0, 0, 0])
    done = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for did, picks in ex.map(run_dialog, dids):
            done += 1
            done_store[did] = {str(c): {str(t): v for t, v in picks[c].items()} for c in picks}
            if done % 10 == 0:
                json.dump(done_store, open(STORE, 'w'))
            okA = okB = True
            for ti in picks[False]:
                aok, bok = picks[False][ti], picks[True][ti]
                n += 1; A += aok; B += bok; wB += (bok and not aok); wA += (aok and not bok)
                d = depth[min(ti, 3)]; d[0] += aok; d[1] += bok; d[2] += 1
                okA &= aok; okB &= bok
            dA += okA; dB += okB
            if done % 10 == 0:
                fr = 100*fails[0]/max(calls[0],1)
                print(f'  {done}/{len(dids)} dialogs: A(think) {100*A/n:.1f}  B(nothink) {100*B/n:.1f}  '
                      f'[fail {fr:.1f}%]', flush=True)
                if fr > 1.0 and calls[0] > 150:
                    print('  !! FAILURE RATE TOO HIGH — aborting to avoid a polluted run', flush=True)
                    raise SystemExit(2)
    json.dump(done_store, open(STORE, 'w'))
    A = B = n = wB = wA = 0; dA = dB = 0
    depth = defaultdict(lambda: [0, 0, 0])
    for did, rec in done_store.items():
        okA = okB = True
        for ti in rec['False']:
            aok = rec['False'][ti]; bok = rec['True'][ti]
            n += 1; A += aok; B += bok; wB += (bok and not aok); wA += (aok and not bok)
            d = depth[min(int(ti), 3)]; d[0] += aok; d[1] += bok; d[2] += 1
            okA &= aok; okB &= bok
        dA += okA; dB += okB
    print(f'\nMERGED over {len(done_store)} dialogs / {n} turns')
    chi = (wB - wA) ** 2 / max(wB + wA, 1)
    print(f'\n=== STACK A/B: {len(dids)} dialogs / {n} turns (API, 8 candidates, architecture X) ===')
    ND = max(len(done_store), 1)
    print(f'  A stack (think history)  : QM-TS {100*A/n:.2f}   IM-TS {100*dA/ND:.2f}')
    print(f'  B stack (NO-think hist)  : QM-TS {100*B/n:.2f}   IM-TS {100*dB/ND:.2f}   (Δ QM {100*(B-A)/n:+.2f})')
    print(f'  McNemar: B-only {wB} / A-only {wA}  chi2={chi:.2f} ({"SIG" if chi > 3.84 else "n.s."})')
    print(f'  API calls {calls[0]}, empty/failed {fails[0]} ({100*fails[0]/max(calls[0],1):.1f}%)')
    for d in sorted(depth):
        x = depth[d]
        print(f'  turn{d}{"+" if d == 3 else ""}: A {100*x[0]/x[2]:.1f}  B {100*x[1]/x[2]:.1f}  (n={x[2]})')


if __name__ == '__main__':
    main()
