#!/usr/bin/env python3
"""Evaluation-only depth/history audit; never feed labels to a trigger."""
import json
import pickle
from collections import Counter,defaultdict
from pathlib import Path
import sqlglot
from sqlglot import exp

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def shape(sql):
    try:
        t=sqlglot.parse_one(sql,read='sqlite')
        if not isinstance(t,exp.Select):return None
        a=t.copy();a.set('where',None);a.set('order',None);a.set('limit',None)
        return dict(body=a.sql(dialect='sqlite',normalize=True),where=bool(t.args.get('where')),
                    canonical=t.sql(dialect='sqlite',normalize=True))
    except sqlglot.errors.SqlglotError:return None


def main():
    report={}
    for ds in ['sparc','cosql']:
        a=pickle.load(open(ROOT/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl','rb'))
        grouped=defaultdict(list)
        for i,t in enumerate(a['turns']):grouped[str(t['did'])].append(i)
        depth=defaultdict(Counter);hist=Counter();firstwrong=Counter()
        for did,ids in grouped.items():
            ids.sort(key=lambda i:a['turns'][i]['tid']);prev=None;hasfailed=False
            for i in ids:
                t=a['turns'][i];d=min(int(t['tid']),4);c=depth[d]
                c['n']+=1;c['selected_correct']+=bool(a['WOK'][i]);c['pool_covered']+=any(a['OK'][i]);c['pool_all_wrong']+=not any(a['OK'][i])
                votes=Counter(s for s in a['SG'][i] if s is not None)
                c['wrong_winner_ge4_same_result_votes']+=not a['WOK'][i] and votes.get(a['w_sig'][i],0)>=4
                if not a['WOK'][i] and not hasfailed:firstwrong[d]+=1;hasfailed=True
                if prev is not None:
                    if not any(a['OK'][i]):
                        hist['all_wrong_followup_turns']+=1
                        hist['all_wrong_followup_previous_all_correct']+=all(a['OK'][prev])
                        hist['all_wrong_followup_previous_pool_has_correct']+=any(a['OK'][prev])
                    for k in range(7):
                        if not a['OK'][i][k]:
                            hist['wrong_followup_candidates']+=1
                            hist['wrong_followup_candidates_previous_correct']+=a['OK'][prev][k]
                            hist['wrong_followup_candidates_previous_wrong']+=not a['OK'][prev][k]
                        old,new=shape(a['turns'][prev]['sqls'][k]),shape(t['sqls'][k])
                        if old and new and old['where'] and not new['where'] and old['body']==new['body']:
                            hist['same_body_where_disappears']+=1
                            hist['same_body_where_disappears_current_correct']+=a['OK'][i][k]
                            gold=shape(t['gold'])
                            hist['same_body_where_disappears_gold_also_has_no_where']+=gold is not None and not gold['where']
                prev=i
        report[ds]=dict(metric='frozen train selector / existing synthetic labels; evaluation-only',
            by_depth={str(d):dict(c,selected_qm=100*c['selected_correct']/c['n'],coverage=100*c['pool_covered']/c['n']) for d,c in sorted(depth.items())},
            first_error_depth=dict(firstwrong),history=dict(hist),
            caveat='Previous error correlation is not proof of causal history contamination. WHERE disappearance alone is not a safe repair trigger.')
        print(ds,json.dumps(report[ds]),flush=True)
    (HERE/'depth_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
