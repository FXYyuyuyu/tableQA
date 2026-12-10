#!/usr/bin/env python3
"""Evaluation-only current seven-chain train headroom, without new model calls."""
import json
import pickle
from collections import Counter,defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def main():
    report={}
    for ds in ('sparc','cosql'):
        a=pickle.load(open(ROOT/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl','rb'))
        groups=defaultdict(list)
        for i,t in enumerate(a['turns']):groups[t['did']].append(i)
        fail=[ids for ids in groups.values() if not all(a['WOK'][i] for i in ids)]
        wrong=[i for i in range(a['n']) if not a['WOK'][i]]
        covered=[any(v) for v in a['OK']]
        unanimous_wrong=[];majority_wrong=[];same_cluster_representative=[]
        for i in wrong:
            votes=Counter(s for s in a['SG'][i] if s is not None)
            winner=a['w_sig'][i]
            n=votes[winner] if winner is not None else 0
            if n>=4:majority_wrong.append(i)
            if n==7:unanimous_wrong.append(i)
            if any(ok and sig==winner and sig is not None for ok,sig in zip(a['OK'][i],a['SG'][i])):
                same_cluster_representative.append(i)
        def perfect_on(indices):
            target=set(indices)
            return sum(all(a['WOK'][i] or i in target for i in ids) for ids in fail)
        single=[ids for ids in fail if sum(not a['WOK'][i] for i in ids)==1]
        s_cov=sum(all(covered[i] for i in ids) for ids in single)
        out=dict(metric='frozen train original+existing synthetic labels, evaluation-only oracle',
            turns=a['n'],dialogues=len(groups),wrong_turns=len(wrong),failed_dialogues=len(fail),
            all_candidates_wrong=sum(not v for v in covered),pool_has_correct_but_selected_wrong=sum(covered[i] for i in wrong),
            pool_oracle_dialogues=sum(all(covered[i] for i in ids) for ids in groups.values()),
            pool_oracle_im=100*sum(all(covered[i] for i in ids) for ids in groups.values())/len(groups),
            selected_im=100*(len(groups)-len(fail))/len(groups),
            exactly_one_wrong_dialogues=len(single),exactly_one_wrong_and_pool_can_rescue=s_cov,
            wrong_winner_with_at_least_four_same_result_votes=len(majority_wrong),
            wrong_winner_with_seven_same_result_votes=len(unanimous_wrong),
            perfect_repair_of_majority_wrong_rescues_dialogues=perfect_on(majority_wrong),
            same_execution_cluster_contains_correct_representative=len(same_cluster_representative),
            perfect_representative_repairs_rescue_dialogues=perfect_on(same_cluster_representative))
        report[ds]=out
        print(ds,json.dumps(out),flush=True)
    (HERE/'headroom.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
