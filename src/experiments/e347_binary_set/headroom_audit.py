#!/usr/bin/env python3
"""Evaluation-only accounting of the user's frozen pool-selection headroom."""
import json
import pickle
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def main():
    events=[json.loads(s) for s in (HERE/'events.jsonl').read_text().splitlines()]
    cases=[json.loads(s) for s in (HERE/'cases.jsonl').read_text().splitlines()]
    cache=pickle.loads((HERE/'work_cache.pkl').read_bytes())
    report=json.loads((HERE/'report.json').read_text())
    out={}
    for ds in ['sparc','cosql']:
        a=pickle.loads((ROOT/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl').read_bytes())
        at={(str(t['did']),int(t['tid'])):i for i,t in enumerate(a['turns'])}
        original=list(map(bool,a['WOK']))
        covered=[any(row) for row in a['OK']]
        same=[covered[i] and not original[i] and any(ok and sig==a['w_sig'][i] for ok,sig in zip(a['OK'][i],a['SG'][i])) for i in range(len(original))]
        result={'baseline_pool_has_answer_but_wrong':sum(c and not w for c,w in zip(covered,original)),
                'baseline_correct_representative_in_original_winning_cluster':sum(same),'arms':{}}
        for action in ['baseline','filter','repair']:
            chosen=original.copy()
            pool=[list(map(bool,row)) for row in a['OK']]
            for c in cases:
                if c['dataset']!=ds or action=='baseline':continue
                if action=='filter':pool[c['index']][c['slot']]=False
                else:pool[c['index']][c['slot']]=cache[('train_label',(ds,c['proposal'],c['gold'],c['db']))]['value']['normal']
            for e in events:
                if e['dataset']!=ds or e['extended'] or e['policy']!='signature' or e['action']!=action:continue
                i=at[(str(e['did']),int(e['tid']))]
                assert original[i]==bool(e['before_ok']), 'Frozen headroom baseline mismatch'
                chosen[i]=bool(e['after_ok'])
            score=report['datasets'][ds]['frozen']['signature_'+action]
            assert score['fallback']==0, 'This accounting requires explicit fallback handling'
            assert abs(100*sum(chosen)/len(chosen)-score['qm'])<1e-8, 'Aggregate label mismatch'
            result['arms']['signature_'+action]={
                'pool_has_answer_but_wrong':sum(any(p) and not w for p,w in zip(pool,chosen)),
                'solved_from_original_same_cluster_headroom':sum(s and w for s,w in zip(same,chosen)),
                'solved_from_original_pool_headroom':sum(c and not b and w for c,b,w in zip(covered,original,chosen)),
                'lost_from_original_selected_correct':sum(b and not w for b,w in zip(original,chosen))}
        out[ds]=result
    (HERE/'selection_headroom.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
