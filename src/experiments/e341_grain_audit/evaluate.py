#!/usr/bin/env python3
"""Complete train census, frozen-selector test and explicit diversity metrics."""
import json
import os
import signal
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(HERE))
from grain import proposals


def judge_bounded(job):
    import tsjudge as tj
    tj.SUITE = str(ROOT / 'src/experiments/e278_train_testsuite/suite_train')
    def expired(*_):
        raise TimeoutError('test-suite comparison exceeded 60 seconds')
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(60)
    try:
        _, result = tj.judge(job)
        return job, dict(original=bool(result[0]), ts=bool(result[1]), error=None)
    except Exception as exc:
        return job, dict(original=None, ts=None, error=str(exc))
    finally:
        signal.alarm(0)


def main():
    ds = sys.argv[1]
    if ds not in ('sparc', 'cosql'):
        raise ValueError('Only train datasets are allowed')
    # Reuse the exact e339 preparation/selector without its candidate scans.
    ns = dict(__name__='frozen_selector', ds=ds, sp='train')
    sys.argv = ['x', ds, 'train']
    source = (ROOT / 'src/experiments/e339_diverse_prompts/div_eval.py').read_text().split('for nm in names:')[0]
    exec(compile(source, 'frozen_div_eval', 'exec'), ns)
    base, winners, selector = ns['BASE'], ns['W0'], ns['S']
    q0, im0 = ns['q0'], ns['i0']
    flags0 = [bool(w['ok']) for w in winners]

    def dialogs(flags):
        d = defaultdict(list)
        for t, f in zip(base, flags): d[t['did']].append(bool(f))
        return {k: all(v) for k, v in d.items()}

    d0 = dialogs(flags0)
    proposals_by_turn = []
    jobs = set()
    for t in base:
        row = []
        for c in t['cands']:
            pp = proposals(c['sql'], t['db'], t['q'])
            row.append(pp)
            for p in pp.values(): jobs.add((p['sql'], t['gold'], t['db']))
        proposals_by_turn.append(row)
    print('PROPOSALS', ds, len(jobs), flush=True)
    cache_path = HERE / f'labels_{ds}.json'
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    missing = sorted(j for j in jobs if '\x1f'.join(j) not in cache)
    with ProcessPoolExecutor(8) as pool:
        for job, label in pool.map(judge_bounded, missing, chunksize=1):
            cache['\x1f'.join(job)] = label
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2))
    errors = [k for k, v in cache.items() if v['error']]
    if errors:
        raise RuntimeError(f'{len(errors)} uncertain labels; refusing to score incomplete audit')
    for t, row in zip(base, proposals_by_turn):
        for pp in row:
            for p in pp.values(): p.update(cache['\x1f'.join((p['sql'], t['gold'], t['db']))])

    covered0 = [any(c['ok'] for c in t['cands']) for t in base]
    cd0 = dialogs(covered0)
    cases, summaries = [], {}
    for variant in ('key_group', 'entity_semijoin'):
        counts = Counter()
        coverage = list(covered0)
        oracle = list(flags0)
        cand = []
        for i, (t, row) in enumerate(zip(base, proposals_by_turn)):
            pp3 = row[3].get(variant)
            orig = t['cands'][3]
            # The branch modifies the prepared voting SQL only; no hidden history update.
            cand.append(dict(orig, sql=pp3['sql'], raw=pp3['sql'], ok=pp3['ts']) if pp3 else dict(orig))
            for k, pp in enumerate(row):
                p = pp.get(variant)
                if not p: continue
                old = t['cands'][k]
                counts['candidate_triggers'] += 1
                counts['candidate_wins'] += bool(p['ts'] and not old['ok'])
                counts['candidate_losses'] += bool(old['ok'] and not p['ts'])
                counts['p3_triggers'] += k == 3
                counts['p3_wins'] += bool(k == 3 and p['ts'] and not old['ok'])
                counts['p3_losses'] += bool(k == 3 and old['ok'] and not p['ts'])
                coverage[i] |= bool(p['ts'])
                oracle[i] |= bool(p['ts'])
                cases.append(dict(variant=variant, did=t['did'], tid=t['tid'], db=t['db'],
                                  question=t['q'], gold=t['gold'], slot=k, old=old['sql'], new=p['sql'],
                                  evidence=p['evidence'], before=bool(old['ok']), after=p['ts'],
                                  pool_before=flags0[i], pool_covered_before=covered0[i]))
        cd = dialogs(coverage)
        od = dialogs(oracle)
        item = dict(counts=counts, new_covered_turns=sum(a and not b for a,b in zip(coverage,covered0)),
                    new_covered_dialogues=sum(cd[d] and not cd0[d] for d in cd),
                    oracle_dialogue_repairs=sum(od[d] and not d0[d] for d in od), modes={})
        for mode, rep in [('eighth', None), ('replace_P3', 3)]:
            newpool = ns['build'](cand, rep)
            w, qm, im, _ = ns['score'](newpool)
            fs = [bool(x['ok']) for x in w]
            ds_new = dialogs(fs)
            bydb = defaultdict(lambda: Counter(turn_wins=0, turn_losses=0, dialogue_wins=0, dialogue_losses=0))
            db_by_did = {t['did']: t['db'] for t in base}
            for t,b,a in zip(base,flags0,fs):
                bydb[t['db']]['turn_wins'] += bool(a and not b)
                bydb[t['db']]['turn_losses'] += bool(b and not a)
            for d in d0:
                bydb[db_by_did[d]]['dialogue_wins'] += bool(ds_new[d] and not d0[d])
                bydb[db_by_did[d]]['dialogue_losses'] += bool(d0[d] and not ds_new[d])
            diffs = np.array([int(ds_new[d])-int(d0[d]) for d in sorted(d0)])
            rng = np.random.default_rng(341)
            boot = diffs[rng.integers(len(diffs),size=(10000,len(diffs)))].mean(axis=1)*100
            item['modes'][mode] = dict(delta_qm=qm-q0, delta_im=im-im0,
                turn_wins=sum(a and not b for a,b in zip(fs,flags0)), turn_losses=sum(b and not a for a,b in zip(fs,flags0)),
                dialogue_wins=sum(ds_new[d] and not d0[d] for d in d0),
                dialogue_losses=sum(d0[d] and not ds_new[d] for d in d0),
                im_bootstrap_95ci=np.quantile(boot,[.025,.975]).tolist(), by_database=dict(bydb))
        summaries[variant] = item
        print('RESULT', ds, variant, json.dumps({k:v for k,v in item.items() if k!='modes'}),
              {m:(round(v['delta_qm'],3),round(v['delta_im'],3)) for m,v in item['modes'].items()}, flush=True)

    # Do not call same-wrong-answer Jaccard a general error correlation measure.
    def diversity(cand):
        x = np.array([not c['ok'] for c in cand], dtype=float)
        sg = [ns['sig'](c,t['db']) for c,t in zip(cand,base)]
        pairs = []
        for k in range(7):
            y = np.array([not t['cands'][k]['ok'] for t in base],dtype=float)
            both = x*y
            same = sum(bool(both[i]) and sg[i] is not None and sg[i]==ns['SG'][i][k] for i in range(len(base)))
            pairs.append(dict(slot=k,double_fault_pct=float(both.mean()*100),
                error_phi=float(np.corrcoef(x,y)[0,1]) if x.std() and y.std() else None,
                same_answer_given_both_wrong_pct=100*same/sum(both) if sum(both) else None,
                legacy_wrong_same_jaccard_pct=100*same/sum(np.maximum(x,y))))
        fs = [c['ok'] for c in cand]
        potential = dialogs([a or b for a,b in zip(flags0,fs)])
        reference = [p for p in pairs if p['slot'] != 3]
        return dict(single_qm=100*sum(fs)/len(fs),
            common_reference_slots=[p['slot'] for p in reference],
            mean_double_fault_on_common_reference=float(np.mean([p['double_fault_pct'] for p in reference])),
            mean_error_phi_on_common_reference=float(np.mean([p['error_phi'] for p in reference])),
            rescue_turns=sum(a and not b for a,b in zip(fs,flags0)),
            oracle_dialogue_repairs=sum(potential[d] and not d0[d] for d in d0),pairs=pairs)

    diversity_report = {'P3':diversity([t['cands'][3] for t in base])}
    ns['PRE'] = 'e340s_' if ds=='sparc' else 'e340t_'
    # load's globals live in ns; labels remain evaluation-only.
    for name in ('pf_lit','pf_inh','pf_val2','pf_alt2'):
        cc = ns['load'](name)
        if len(cc)!=len(base): raise RuntimeError('candidate coverage mismatch')
        diversity_report[name] = diversity(cc)
    report = dict(dataset=ds, split='train', metric='synthetic TS, frozen selection, independent histories',
                  n_turns=len(base),n_dialogues=len(d0),baseline=dict(qm=q0,im=im0),
                  proposals=summaries,diversity=diversity_report)
    (HERE/f'report_{ds}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    (HERE/f'cases_{ds}.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in cases))
    print('COMPLETE',ds,flush=True)


if __name__=='__main__':
    main()
