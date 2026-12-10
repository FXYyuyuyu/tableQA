"""Audit the majority-override / reliability-reversal experiment on Turn 0."""
import os, sys, json
from pathlib import Path
from collections import defaultdict, Counter

os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1', UNCAST='1', R2_PREC='1')
sys.path.insert(0, 'src/experiments/e273_select_train')
import sel as S

OUT = Path('src/experiments/e403_first_turn_reliability')
OUT.mkdir(parents=True, exist_ok=True)

sparc_train = json.loads(Path('src/experiments/e383_baseline_interface/pool_sparc_baseline.json').read_text())
cosql_train = json.loads(Path('src/experiments/e383_baseline_interface/pool_cosql_baseline.json').read_text())

report = {}
all_cases = {}

for ds, data in [('sparc', sparc_train), ('cosql', cosql_train)]:
    S.set_ctx(data)
    
    cases = []
    wins = 0
    losses = 0
    both_wrong = 0
    both_correct = 0
    
    t0s = [t for t in data if int(t['tid']) == 0]
    
    for t in t0s:
        chosen = S.select(t, prune=False, use_route=False)
        c5 = t['cands'][5]
        
        e_chosen = S.exq(chosen['sql'], t['db'])
        e_5 = S.exq(c5['sql'], t['db'])
        sig_chosen = e_chosen['sig'] if e_chosen else None
        sig_5 = e_5['sig'] if e_5 else None
        
        win_ok = bool(chosen['ok'])
        s5_ok = bool(c5['ok'])
        
        if sig_chosen != sig_5:
            # Disagreement
            if s5_ok and not win_ok:
                outcome = 'win'
                wins += 1
            elif win_ok and not s5_ok:
                outcome = 'loss'
                losses += 1
            else:
                outcome = 'both_wrong'
                both_wrong += 1
                
            cases.append({
                'did': str(t['did']),
                'tid': int(t['tid']),
                'db': t['db'],
                'q': t['q'],
                'gold': t['gold'],
                'win_slot': chosen['slot'],
                'win_sql': chosen['sql'],
                'win_ok': win_ok,
                'slot5_sql': c5['sql'],
                'slot5_ok': s5_ok,
                'outcome': outcome
            })
        else:
            both_correct += (win_ok and s5_ok)
            
    report[ds] = {
        'total_turn0': len(t0s),
        'disagreements': len(cases),
        'disagreement_pct': round(100 * len(cases) / len(t0s), 2),
        'wins': wins,
        'losses': losses,
        'both_wrong': both_wrong,
        'net_delta_turns': wins - losses,
        'both_agreed_correct': both_correct
    }
    all_cases[ds] = cases

(OUT / 'reversal_report.json').write_text(json.dumps(report, indent=2))
(OUT / 'cases_reversal.json').write_text(json.dumps(all_cases, indent=2))

print('Saved reversal_report.json and cases_reversal.json')
for ds, r in report.items():
    print(f"=== {ds.upper()} ===")
    print(f"  Total Turn 0: {r['total_turn0']}")
    print(f"  Disagreements with baseline: {r['disagreements']} ({r['disagreement_pct']}%)")
    print(f"  Wins (Slot 5 correct, Baseline wrong): {r['wins']}")
    print(f"  Losses (Baseline correct, Slot 5 wrong): {r['losses']}")
    print(f"  Both Wrong: {r['both_wrong']}")
    print(f"  Net TS Change: {r['net_delta_turns']:+d} turns")
