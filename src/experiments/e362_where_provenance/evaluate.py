#!/usr/bin/env python3
"""Replay e358 and the fixed new WHERE contract on the full mirrored train."""
import copy
import importlib.util
import json
import os
import signal
import sys
from collections import Counter,defaultdict
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2]
os.chdir(R);sys.path[:0]=[str(R),str(R/'src'),str(R/'src/experiments/e350_normalized_history')]
from rule import Selector,propose
import evaluate as history_eval


def write(name,value):(H/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    write('status.json',dict(state='loading_frozen_train'))
    nses=history_eval.load_frozen()
    spec=importlib.util.spec_from_file_location('e358_provenance_baseline',R/'src/experiments/e357_contract_select/selector.py')
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    extra=json.loads((R/'src/experiments/e341_grain_audit/labels_extra_cosql.json').read_text())
    original=json.loads((R/'src/experiments/e357_contract_select/report.json').read_text())
    report=dict(datasets={},definition='Full frozen train proxy; e358 vs e358 plus WHERE provenance, same configuration')
    events=[];census=[]
    def expired(*_):raise TimeoutError('selection step180s exceeded; unknown, do not score')
    signal.signal(signal.SIGALRM,expired)
    for ds,ns in nses.items():
        S=ns['S'];table=copy.deepcopy(ns['BASE']);S.set_ctx(table)
        baseline=mod.Selector(S);strategy=Selector(S,mod.Selector(S),mod.T.contract)
        before=[];after=[];previous={};tally=Counter()
        for i,t in enumerate(table):
            signal.alarm(180)
            chosen=baseline.choose(t);before.append(chosen)
            key=str(t['did'])
            for c in t['cands']:
                p=propose(c['sql'],t['db'],t['q'],previous.get(key))
                tally['all_candidates']+=1;tally['correct_candidates']+=bool(c['ok'])
                if p:
                    matches=[x for x in t['cands'] if __import__('rule').features(x['sql'],t['db'])['fingerprint']==p['fingerprint']]
                    tally['flagged_candidates']+=1;tally['flagged_correct_candidates']+=bool(c['ok'])
                    census.append(dict(dataset=ds,index=i,did=key,tid=t['tid'],slot=c['slot'],db=t['db'],q=t['q'],before=c['sql'],before_ok=bool(c['ok']),matching_slots=[x['slot'] for x in matches],matching_correct=sum(bool(x['ok']) for x in matches),**p))
            p=propose(chosen['sql'],t['db'],t['q'],previous.get(key))
            tally['all_current_winners']+=1;tally['correct_current_winners']+=bool(chosen['ok'])
            tally['flagged_current_winners']+=bool(p);tally['flagged_correct_current_winners']+=bool(p and chosen['ok'])
            after.append(strategy.choose(t));previous[key]=dict(sql=chosen['sql'],q=t['q']);signal.alarm(0)
        result={}
        for protocol in (['frozen','extended'] if ds=='cosql' else ['frozen']):
            def ok(c,t):
                value=bool(c['ok'])
                if value and protocol=='extended' and (R/'src/experiments/e341_grain_audit/suite_cosql_extra_v1'/t['db']).exists():
                    v=extra['\x1f'.join((c['sql'],t['gold'],t['db']))];assert not v['error'];value=bool(v['ok'])
                return value
            b=[ok(c,t) for c,t in zip(before,table)];a=[ok(c,t) for c,t in zip(after,table)]
            bm=history_eval.metrics(table,b);am=history_eval.metrics(table,a)
            bd=history_eval.flags_dialog(table,b);ad=history_eval.flags_dialog(table,a)
            result[protocol]=dict(baseline=bm,proposal=am,delta_qm=am['qm']-bm['qm'],delta_im=am['im']-bm['im'],
                turn_wins=sum(x and not y for x,y in zip(a,b)),turn_losses=sum(y and not x for x,y in zip(a,b)),
                dialogue_wins=sum(ad[d] and not bd[d] for d in bd),dialogue_losses=sum(bd[d] and not ad[d] for d in bd))
            for t,x,y,c,d in zip(table,b,a,before,after):
                if c['sql']!=d['sql']:events.append(dict(dataset=ds,protocol=protocol,did=t['did'],tid=t['tid'],db=t['db'],q=t['q'],before=c['sql'],after=d['sql'],before_ok=x,after_ok=y))
        report['datasets'][ds]=dict(results=result,census=dict(tally),runtime_events=strategy.events)
        # Compare to the already sealed e357 baseline; no silent comparator change.
        expected=original['datasets'][ds]['frozen']['selected']
        assert abs(result['frozen']['baseline']['qm']-expected['qm'])<1e-8
        assert abs(result['frozen']['baseline']['im']-expected['im'])<1e-8
        print('RESULT',ds,result,dict(tally),flush=True)
    vals=[x['results']['frozen'] for x in report['datasets'].values()]
    ext=report['datasets']['cosql']['results']['extended']
    report['pass_gate']=all(x['delta_qm']>=-1e-8 and x['delta_im']>=-1e-8 for x in vals) and any(x['delta_im']>1e-8 for x in vals) and ext['delta_qm']>=-1e-8 and ext['delta_im']>=-1e-8
    write('report.json',report)
    for name,rows in [('events.jsonl',events),('census.jsonl',census)]:
        (H/name).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
    write('status.json',dict(state='complete',pass_gate=report['pass_gate']))


if __name__=='__main__':
    try:main()
    except Exception as exc:write('status.json',dict(state='failed',error=repr(exc)));raise
