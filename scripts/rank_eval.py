#!/usr/bin/env python3
"""
[NEW] Learning-to-Rank evaluation over a (possibly HETEROGENEOUS) K-candidate pool.

Reports, per question's candidate set, whether each ranker pushes EX-correct candidates to the top,
and how much the ORACLE ceiling rises when a second model is added.

Rankers:
  genorder  : generation order (first sample ~ greedy)
  selfcons  : execution self-consistency, column-canonical (MBR-Exec)
  xmodel    : cross-model agreement (denotations multiple models produce independently)
  xmodel+sc : cross-model agreement + self-consistency tie-break
  unary     : hand-crafted potentials (φ_valid+φ_ground)   [baseline, expected weak]
Plus per-turn unary vs TRAJECTORY (unary + pairwise φ_trans) Viterbi.

Usage: python scripts/rank_eval.py --pool log/.../candidates_k8.json [--k 3]
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from t2sql import ranking, transition

W = {'valid': 1.0, 'ground': 1.0, 'trans': 1.0}


def nanmean(xs):
    xs = [x for x in xs if x == x]
    return mean(xs) if xs else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', required=True)
    ap.add_argument('--k', type=int, default=3)
    a = ap.parse_args()
    pool = json.load(open(a.pool, encoding='utf-8'))

    RANKERS = ['genorder', 'selfcons', 'xmodel', 'xmodel+sc', 'unary']
    M = {r: {'top1': [], 'mrr': [], f'recall@{a.k}': [], f'ndcg@{a.k}': []} for r in RANKERS}
    oracle_hits, n_turns, ncands = [], 0, []
    src_oracle = defaultdict(list)          # per-source-model oracle (ceiling contribution)

    pt_top1, tj_top1, pt_em, tj_em = [], [], [], []

    for did, dlg in pool.items():
        db = dlg['db_id']
        traj_turns = []
        pt_ok_all, tj_ok_all = True, True
        for turn in dlg['turns']:
            cands = [{'sql': c['sql'], 'correct': c['correct'], 'db_id': db,
                      'utterance': turn['utterance'], 'source': c.get('source', '?')}
                     for c in turn['candidates']]
            if not cands:
                continue
            for c in cands:
                ranking.annotate(c, W)
            n_turns += 1
            ncands.append(len(cands))
            rel_all = [c['correct'] for c in cands]
            oracle_hits.append(ranking.oracle(rel_all))
            # per-source oracle + union
            bysrc = defaultdict(list)
            for c in cands:
                bysrc[str(c['source']).split('+')[0]].append(c['correct'])
            for s, rl in bysrc.items():
                src_oracle[s].append(ranking.oracle(rl))
            src_oracle['UNION'].append(ranking.oracle(rel_all))

            sc = ranking.self_consistency_energy(cands)
            xm = ranking.cross_model_energy(cands)
            rels = {
                'genorder':  [bool(c['correct']) for c in cands],
                'selfcons':  ranking.rank_by(cands, key=lambda c: sc[id(c)]),
                'xmodel':    ranking.rank_by(cands, key=lambda c: xm[id(c)]),
                'xmodel+sc': ranking.rank_by(cands, key=lambda c: (xm[id(c)], sc[id(c)])),
                'unary':     ranking.rank_by(cands, key=lambda c: c['_unary']),
            }
            for tag, rel in rels.items():
                M[tag]['top1'].append(ranking.top1(rel))
                M[tag]['mrr'].append(ranking.mrr(rel))
                M[tag][f'recall@{a.k}'].append(ranking.recall_at_k(rel, a.k))
                M[tag][f'ndcg@{a.k}'].append(ranking.ndcg_at_k(rel, a.k))

            # trajectory uses the best ranker (xmodel+sc) as unary base, + pairwise φ_trans
            for c in cands:
                c['_base'] = xm[id(c)] + 0.001 * sc[id(c)]
            pick = min(range(len(cands)), key=lambda i: (cands[i]['_base'], i))
            pt_ok = bool(cands[pick]['correct']); pt_top1.append(pt_ok); pt_ok_all &= pt_ok
            traj_turns.append({'cands': cands, 'move': transition.classify(turn['utterance'])})

        if traj_turns:
            path = ranking.viterbi_base(traj_turns, W, base_key='_base')
            for t, j in enumerate(path):
                ok = bool(traj_turns[t]['cands'][j]['correct'])
                tj_top1.append(ok); tj_ok_all &= ok
            pt_em.append(1.0 if pt_ok_all else 0.0)
            tj_em.append(1.0 if tj_ok_all else 0.0)

    print(f'pool: {len(pool)} dialogs, {n_turns} turns, avg N={mean(ncands):.1f}')
    print('ORACLE ceiling by source (a correct candidate exists among that source\'s candidates):')
    for s in sorted(src_oracle):
        print(f'  {s:<16} {100*mean(src_oracle[s]):5.1f}%')
    print()
    print(f'=== per-turn ranking (avg over {n_turns} turns) ===')
    print(f'  {"ranker":<11} {"Top-1":>7} {"MRR":>7} {"Rec@"+str(a.k):>7} {"NDCG@"+str(a.k):>8}')
    for r in RANKERS:
        print(f'  {r:<11} {100*mean(M[r]["top1"]):6.1f}% {mean(M[r]["mrr"]):7.3f} '
              f'{100*nanmean(M[r][f"recall@{a.k}"]):6.1f}% {nanmean(M[r][f"ndcg@{a.k}"]):8.3f}')
    print(f'  {"ORACLE":<11} {100*mean(oracle_hits):6.1f}% (ceiling)')

    print(f'\n=== best-unary vs TRAJECTORY (+ pairwise φ_trans) ===')
    print(f'  per-turn  : Top-1 {100*mean(pt_top1):.1f}%   dialogue-EM {100*mean(pt_em):.1f}%')
    print(f'  trajectory: Top-1 {100*mean(tj_top1):.1f}%   dialogue-EM {100*mean(tj_em):.1f}%')


if __name__ == '__main__':
    main()
