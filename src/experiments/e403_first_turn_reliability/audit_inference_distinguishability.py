"""Systematic evaluation of unsupervised, inference-time distinguishability on Turn 0."""
import os, sys, json, re
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1', UNCAST='1', R2_PREC='1')
sys.path.insert(0, 'src/experiments/e273_select_train')
import sel as S

OUT = Path('src/experiments/e403_first_turn_reliability')
OUT.mkdir(parents=True, exist_ok=True)

# Load full train pools
sparc_train = json.loads(Path('src/experiments/e383_baseline_interface/pool_sparc_baseline.json').read_text())
cosql_train = json.loads(Path('src/experiments/e383_baseline_interface/pool_cosql_baseline.json').read_text())

# Load full dev pools
sparc_dev = json.loads(Path('src/experiments/e273_select_train/cache_dev_e335ng_s.json').read_text())
cosql_dev = json.loads(Path('src/experiments/e273_select_train/cache_dev_e335ng_c.json').read_text())

for d in [sparc_dev, cosql_dev]:
    for t in d:
        t['cands'] = t['cands'][:7]

slot_prio = {0: 7, 5: 6, 3: 5, 6: 4, 1: 3, 4: 2, 2: 1}

def bootstrap_ci(diff_arr, den_arr, seed=403, n_boot=10000):
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(diff_arr), size=(n_boot, len(diff_arr)))
    boot_diff = diff_arr[idx].sum(axis=1)
    boot_den = den_arr[idx].sum(axis=1)
    boot_vals = 100 * boot_diff / boot_den
    return [float(np.percentile(boot_vals, 2.5)), float(np.percentile(boot_vals, 97.5))]

def evaluate_on_dataset(data, select_fn_t0):
    S.set_ctx(data)
    flags_base = []
    flags_new = []
    by_did_base = defaultdict(list)
    by_did_new = defaultdict(list)
    
    for t in data:
        c_base = S.select(t, prune=False, use_route=False)
        base_ok = bool(c_base['ok'])
        flags_base.append(base_ok)
        by_did_base[t['did']].append(base_ok)
        
        if int(t['tid']) == 0:
            c_new = select_fn_t0(t)
            new_ok = bool(c_new['ok'])
        else:
            new_ok = base_ok
            
        flags_new.append(new_ok)
        by_did_new[t['did']].append(new_ok)
        
    tw = sum(n and not b for b, n in zip(flags_base, flags_new))
    tl = sum(b and not n for b, n in zip(flags_base, flags_new))
    
    dw = sum(all(by_did_new[d]) and not all(by_did_base[d]) for d in by_did_base)
    dl = sum(all(by_did_base[d]) and not all(by_did_new[d]) for d in by_did_base)
    
    # Bootstrap CI for QM-TS
    b_arr = np.array(flags_base, int)
    n_arr = np.array(flags_new, int)
    diff_qm = n_arr - b_arr
    den_qm = np.ones(len(b_arr), int)
    ci_qm = bootstrap_ci(diff_qm, den_qm)
    
    # Bootstrap CI for IM-TS
    d_base = np.array([all(by_did_base[d]) for d in by_did_base], int)
    d_new = np.array([all(by_did_new[d]) for d in by_did_new], int)
    diff_im = d_new - d_base
    den_im = np.ones(len(d_base), int)
    ci_im = bootstrap_ci(diff_im, den_im)
    
    qm_base = 100 * sum(flags_base) / len(flags_base)
    qm_new = 100 * sum(flags_new) / len(flags_new)
    im_base = 100 * sum(d_base) / len(d_base)
    im_new = 100 * sum(d_new) / len(d_new)
    
    return {
        'qm_base': round(qm_base, 2),
        'qm_new': round(qm_new, 2),
        'qm_delta': round(qm_new - qm_base, 3),
        'qm_ci': [round(x, 3) for x in ci_qm],
        'im_base': round(im_base, 2),
        'im_new': round(im_new, 2),
        'im_delta': round(im_new - im_base, 3),
        'im_ci': [round(x, 3) for x in ci_im],
        'turn_wins': tw,
        'turn_losses': tl,
        'dialogue_wins': dw,
        'dialogue_losses': dl
    }

# Policy 1: Slot Reliability Tie-Breaker
def policy_slot_prio(t):
    db = t['db']; cands = [dict(c) for c in t['cands']]
    g = defaultdict(list)
    for j, c in enumerate(cands):
        e = S.exq(c['sql'], db)
        if e is not None: g[e['sig']].append(j)
    if not g: return cands[0]
    
    def ckey(s):
        mem_slots = [cands[j]['slot'] for j in g[s]]
        best_slot_prio = max(slot_prio.get(sl, 0) for sl in mem_slots)
        sum_prio = sum(slot_prio.get(sl, 0) for sl in mem_slots)
        return (len(g[s]), best_slot_prio, sum_prio)
        
    s_ = max(g, key=ckey)
    mem = g[s_]
    if s_[0] == ():
        h = defaultdict(list)
        for j, c in enumerate(cands):
            e = S.exq(c['sql'], db)
            if e is not None: h[(e['sig'], S.K_p4(c['sql'], db))].append(j)
        if h: mem = h[max(h, key=lambda s: (len(h[s]), max(slot_prio.get(cands[j]['slot'], 0) for j in h[s])))]
        
    # stage 2
    if len(mem) < 2: return cands[mem[0]]
    mem_cands = [cands[j] for j in mem]
    cc = Counter(S.exq(c['sql'], db)['cols'] for c in mem_cands if S.exq(c['sql'], db))
    if cc:
        top_cols = max(cc.items(), key=lambda kv: kv[1])[0]
        mem_cands = [c for c in mem_cands if S.exq(c['sql'], db) and S.exq(c['sql'], db)['cols'] == top_cols] or mem_cands
    import ground_core as _GC
    return max(mem_cands, key=lambda c: (-_GC.UG(c['sql'], t.get('ctx'))[0], S.IXP * _GC.ix(c['sql']), float(S.SIGN @ S.form(c['sql'])), slot_prio.get(c['slot'], 0)))

# Policy 2: Margin Guarded Simplicity (Only intervene when N1 == N2 or margin <= 1 and fewer joins)
def policy_simplicity_guard(t):
    db = t['db']; cands = [dict(c) for c in t['cands']]
    g = defaultdict(list)
    for j, c in enumerate(cands):
        e = S.exq(c['sql'], db)
        if e is not None: g[e['sig']].append(j)
    if not g: return cands[0]
    
    sorted_g = sorted(g.items(), key=lambda kv: len(kv[1]), reverse=True)
    top_len = len(sorted_g[0][1])
    
    # Check if there is a tie
    tied = [s for s, mem in sorted_g if len(mem) == top_len]
    if len(tied) >= 2:
        # Prefer fewer joins on tie
        def tie_key(s):
            c0 = cands[g[s][0]]
            joins = c0['sql'].lower().count(' join ')
            best_prio = max(slot_prio.get(cands[j]['slot'], 0) for j in g[s])
            return (-joins, best_prio)
        s_ = max(tied, key=tie_key)
        mem = g[s_]
    else:
        s_ = sorted_g[0][0]
        mem = sorted_g[0][1]
        
    if s_[0] == ():
        h = defaultdict(list)
        for j, c in enumerate(cands):
            e = S.exq(c['sql'], db)
            if e is not None: h[(e['sig'], S.K_p4(c['sql'], db))].append(j)
        if h: mem = h[max(h, key=lambda s: (len(h[s]), -min(cands[j]['slot'] for j in h[s])))]
        
    return S.stage2([cands[j] for j in mem], db, 'form', t.get('ctx'))

policies = {
    'slot_priority_tie_breaking': policy_slot_prio,
    'simplicity_join_tie_breaking': policy_simplicity_guard
}

all_eval = {}

for pol_name, fn in policies.items():
    all_eval[pol_name] = {}
    for split, s_d, c_d in [('train', sparc_train, cosql_train), ('dev', sparc_dev, cosql_dev)]:
        all_eval[pol_name][split] = {
            'sparc': evaluate_on_dataset(s_d, fn),
            'cosql': evaluate_on_dataset(c_d, fn)
        }

(OUT / 'distinguishability_eval.json').write_text(json.dumps(all_eval, indent=2))
print('Saved distinguishability_eval.json')

for pol, splits in all_eval.items():
    print(f'================= {pol.upper()} =================')
    for split, dss in splits.items():
        for ds, res in dss.items():
            print(f"{split.upper()} {ds.upper()}: QM={res['qm_base']}->{res['qm_new']} (Δ={res['qm_delta']:+.3f}, CI={res['qm_ci']}) | IM={res['im_base']}->{res['im_new']} (Δ={res['im_delta']:+.3f}, CI={res['im_ci']}) | turns: +{res['turn_wins']}/-{res['turn_losses']} | dials: +{res['dialogue_wins']}/-{res['dialogue_losses']}")
