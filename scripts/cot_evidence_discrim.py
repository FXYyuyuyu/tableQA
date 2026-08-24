#!/usr/bin/env python3
"""[NEW] Within-turn discrimination of VERIFIABLE CoT evidence, on a CoT trellis (with saved
`response` per candidate). For each turn that has BOTH a correct and a wrong candidate, extract the
CoT-derived evidence (reasoning<->SQL faithfulness, claim/intent consensus) + execution self-
consistency, and measure each feature's pooled pairwise accuracy over (correct, wrong) pairs.

This answers: beyond execution self-consistency, do the CoT verifiable-evidence signals discriminate
the correct candidate within a turn? Keep >=0.55 for the selection energy / global decoder.

Usage: python scripts/cot_evidence_discrim.py --trellis .../pipeline_cot_selfcons_n60/trellis.json
"""
import argparse, json, os, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from t2sql import executor, state as state_mod, schema as schema_mod, ranking, cot_evidence, potentials


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trellis', required=True)
    a = ap.parse_args()
    trellis = json.load(open(a.trellis, encoding='utf-8'))
    SCH = schema_mod.load()
    if not any(c.get('response') for d in trellis.values() for t in d['turns'] for c in t['candidates']):
        sys.exit('this trellis has no per-candidate `response` -> re-run run_pipeline.py (now saves CoT).')

    hi = defaultdict(lambda: [0, 0.0])
    n_turns = n_pairs = 0
    for did, dlg in trellis.items():
        db = dlg['db_id']; sch = SCH.get(db, {'cols': set(), 'by_tab': {}, 'col_type': {}})
        for turn in dlg['turns']:
            cs = turn['candidates']
            corr = [bool(c['correct']) for c in cs]
            if not (any(corr) and not all(corr)):
                continue
            for c in cs:
                c['db_id'] = db                                 # saved trellis omits runtime fields
                c['_ex'] = executor.run(c['sql'], db)
                c['_st'] = state_mod.extract(c['sql'], c['_ex'])
                c['_pa'] = cot_evidence.parse_cot(c.get('response', ''), sch)
            sc = ranking.self_consistency_energy(cs)
            cons = cot_evidence.consensus([c['_pa'] for c in cs])
            feats = []
            for i, c in enumerate(cs):
                f = cot_evidence.features(c['_pa'], c['_st'])   # link/proj/intent faithful
                f['self_consistency'] = -sc[id(c)]              # higher = more consensus (all higher=better)
                # schema-grounding potentials (negated -> higher = fewer violations = better)
                f['g_exist'] = -potentials.phi_exist(c['_st'], sch)
                f['g_domain'] = -potentials.phi_domain(c['_st'], db, sch)
                f['g_agg_group'] = -potentials.phi_agg_group(c['_st'])
                f['g_type'] = -potentials.phi_type(turn['utterance'], c['_st'], c['_ex'], sch)
                f['g_proj'] = -potentials.phi_proj(turn['utterance'], c['_st'])   # projection convention
                f['g_card'] = -potentials.phi_card(turn['utterance'], c['_ex'])   # cardinality convention
                f.update(cons[i])
                feats.append(f)
            n_turns += 1
            pos = [i for i in range(len(cs)) if corr[i]]
            neg = [i for i in range(len(cs)) if not corr[i]]
            for pi in pos:
                for ni in neg:
                    n_pairs += 1
                    for k in feats[pi]:
                        vp, vn = feats[pi][k], feats[ni].get(k, 0)
                        hi[k][0] += 1
                        hi[k][1] += 1.0 if vp > vn else (0.5 if vp == vn else 0.0)

    print(f'turns with both correct&wrong: {n_turns}   pairs: {n_pairs}\n')
    print('WITHIN-TURN pairwise accuracy of CoT verifiable evidence:')
    print(f'  {"feature":<20}{"acc":>7}{"dir":>7}   power')
    rows = [(k, s / n if n else 0.5, max(s / n, 1 - s / n) if n else 0.5) for k, (n, s) in hi.items()]
    for k, acc, power in sorted(rows, key=lambda x: -x[2]):
        d = 'higher' if acc >= 0.5 else 'lower'
        tag = ' <== USE' if power >= 0.55 else (' weak' if power >= 0.52 else '')
        print(f'  {k:<20}{acc:6.3f}{d:>7}   {"#"*int((power-0.5)*120)}{tag}')


if __name__ == '__main__':
    main()
