"""Audit slot reliability and single-chain accuracy across train and dev splits."""
import os, sys, json
from pathlib import Path
from collections import defaultdict, Counter

os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1', UNCAST='1', R2_PREC='1')
sys.path.insert(0, 'src/experiments/e273_select_train')
import sel as S

OUT = Path('src/experiments/e403_first_turn_reliability')
OUT.mkdir(parents=True, exist_ok=True)

# 1. Train pools
sparc_train = json.loads(Path('src/experiments/e383_baseline_interface/pool_sparc_baseline.json').read_text())
cosql_train = json.loads(Path('src/experiments/e383_baseline_interface/pool_cosql_baseline.json').read_text())

# 2. Dev pools
sparc_dev = json.loads(Path('src/experiments/e273_select_train/cache_dev_e335ng_s.json').read_text())
cosql_dev = json.loads(Path('src/experiments/e273_select_train/cache_dev_e335ng_c.json').read_text())

# Strip to 7 slots
for d in [sparc_dev, cosql_dev]:
    for t in d:
        t['cands'] = t['cands'][:7]

slot_names_train = ['firstA_lesson', 'plan2', 'edit', 'shapefirst', 'e005_nothink', 'opfirst_a7', 'chainrw_v2']
slot_names_dev = ['lessonfirst', 'plan2', 'edit', 'shapefirst_fix', 'e005', 'opfirst_a7', 'chainrw_bankv2']

results = {}

for split_name, s_data, c_data, is_dev in [('train', sparc_train, cosql_train, False), ('dev', sparc_dev, cosql_dev, True)]:
    results[split_name] = {}
    for ds_name, data in [('sparc', s_data), ('cosql', c_data)]:
        t0s = [t for t in data if int(t['tid']) == 0]
        follows = [t for t in data if int(t['tid']) > 0]
        
        t0_counts = Counter()
        follow_counts = Counter()
        all_counts = Counter()
        
        for t in t0s:
            for c in t['cands']:
                if c['ok']: t0_counts[c['slot']] += 1
        for t in follows:
            for c in t['cands']:
                if c['ok']: follow_counts[c['slot']] += 1
        for t in data:
            for c in t['cands']:
                if c['ok']: all_counts[c['slot']] += 1
                
        results[split_name][ds_name] = {
            'n_dialogues': len(set(t['did'] for t in data)),
            'n_turns_total': len(data),
            'n_turn0': len(t0s),
            'n_followups': len(follows),
            'turn0_accuracy': {
                s: {
                    'correct': t0_counts[s],
                    'total': len(t0s),
                    'pct': round(100 * t0_counts[s] / len(t0s), 2)
                } for s in range(7)
            },
            'followup_accuracy': {
                s: {
                    'correct': follow_counts[s],
                    'total': len(follows),
                    'pct': round(100 * follow_counts[s] / len(follows), 2)
                } for s in range(7)
            },
            'all_accuracy': {
                s: {
                    'correct': all_counts[s],
                    'total': len(data),
                    'pct': round(100 * all_counts[s] / len(data), 2)
                } for s in range(7)
            }
        }

# Compute combined train ranking
train_comb = {}
for s in range(7):
    p_s = results['train']['sparc']['turn0_accuracy'][s]['pct']
    p_c = results['train']['cosql']['turn0_accuracy'][s]['pct']
    mean_p = round((p_s + p_c) / 2, 2)
    train_comb[s] = {'sparc_pct': p_s, 'cosql_pct': p_c, 'mean_pct': mean_p}

ranking = sorted(range(7), key=lambda s: train_comb[s]['mean_pct'], reverse=True)
results['ranking_derivation'] = {
    'combined_turn0_scores': train_comb,
    'descending_slot_order': ranking,
    'formula': 'mean(sparc_train_turn0_pct, cosql_train_turn0_pct)'
}

(OUT / 'slot_reliability.json').write_text(json.dumps(results, indent=2))
print('Saved slot_reliability.json')
print('Slot ranking on Train Turn 0:', ranking)
for r, s in enumerate(ranking, 1):
    print(f"  Rank {r}: Slot {s} ({train_comb[s]['mean_pct']}%) [SParC: {train_comb[s]['sparc_pct']}%, CoSQL: {train_comb[s]['cosql_pct']}%]")
