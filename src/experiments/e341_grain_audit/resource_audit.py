#!/usr/bin/env python3
"""Audit the completed e340 resource screen without generating or changing labels."""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
E340 = ROOT/'src/experiments/e340_error_targeted'
HERE = Path(__file__).resolve().parent
STOP = set('a an the of to in on for from with by and or is are was were be been it that this these those them their its what which who how many much show me give list all please find tell can you i do does did have has had each every as than then also about'.split())

def tokens(text):
    return set(re.findall('[a-z0-9]+',text.lower()))

def load(name):
    return json.loads((ROOT/'src/experiments/e273_select_train'/name).read_text())

def main():
    bank = list(map(json.loads,(E340/'contrast2_bank_reviewed.jsonl').read_text().splitlines()))
    for b in bank:
        b['_t'] = tokens((b['prev_q'][-1] if b['prev_q'] else '')+' '+b['q'])
    report = dict(note='Completed train first-turn screen; no IM estimate. Relevance diagnostics are descriptive, not a gold-based retrieval rule.',
                  bank_size=len(bank),bank_first_turn=sum(not b['prev_q'] for b in bank),datasets={})
    cases = []
    for ds,tag,base,label_file in [
        ('sparc','s','e216_e055fp_firstA','src/experiments/e278_train_testsuite/ts_labels_train.json'),
        ('cosql','t','e326t_e055fp_lesson','src/experiments/e326_cosql_train_mirror/ts_labels_e326.json')]:
        labels = json.loads((ROOT/label_file).read_text())
        bt = {(t['did'],int(t['tid'])):t for t in load(f'cache_train_e334_{base}.json') if int(t['tid'])==0}
        def ok(t):
            c=t['cands'][0]
            key='\x1f'.join((c['sql'],t['gold'],t['db']))
            if c['sql'] and key not in labels: raise RuntimeError('missing TS label')
            return bool(c['sql']) and bool(labels.get(key,0))
        modes = {}
        retrieval = Counter()
        reused = Counter()
        for variant in ('ft_both','ft_con2'):
            xt={(t['did'],int(t['tid'])):t for t in load(f'cache_train_e340_e340{tag}_{variant}.json')}
            if xt.keys()!=bt.keys(): raise RuntimeError('sample mismatch')
            wins=losses=correct=0
            for key,b in bt.items():
                t=xt[key]
                if (b['db'],b['q'],b['gold'])!=(t['db'],t['q'],t['gold']):raise RuntimeError('identity mismatch')
                before,after=ok(b),ok(t)
                correct+=after; wins+=after and not before; losses+=before and not after
                hits=[]
                if variant=='ft_con2':
                    qt=tokens(b['q'])
                    eligible=[x for x in bank if x['db']!=b['db']]
                    hits=sorted(eligible,key=lambda x:-len(qt&x['_t'])/max(1,len(qt|x['_t'])))[:3]
                    retrieval['queries']+=1
                    retrieval['queries_no_first_turn_example']+=not any(not x['prev_q'] for x in hits)
                    for x in hits:
                        retrieval['retrieved_examples']+=1
                        retrieval['retrieved_followup_examples']+=bool(x['prev_q'])
                        retrieval['retrieved_zero_content_overlap']+=not bool((qt-STOP)&(x['_t']-STOP))
                        reused['|'.join(map(str,x['key']))]+=1
                if before!=after:
                    cases.append(dict(dataset=ds,variant=variant,did=key[0],db=b['db'],question=b['q'],
                                      gold=b['gold'],baseline_sql=b['cands'][0]['sql'],candidate_sql=t['cands'][0]['sql'],
                                      before=before,after=after,
                                      retrieved=[dict(key=x['key'],question=x['q'],history=x['prev_q'],why=x['why']) for x in hits]))
            bq=100*sum(ok(t) for t in bt.values())/len(bt)
            modes[variant]=dict(n=len(bt),baseline_qm=bq,candidate_qm=100*correct/len(bt),
                                delta_qm=100*correct/len(bt)-bq,wins=wins,losses=losses)
        report['datasets'][ds]=dict(modes=modes,retrieval=dict(retrieval),most_reused=reused.most_common(5))
    (HERE/'resource_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    (HERE/'resource_cases.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in cases))
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
