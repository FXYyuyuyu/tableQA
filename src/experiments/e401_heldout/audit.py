"""Diagnose exact execution clusters for the 18 preidentified dev failures."""
import json
import os
import pickle
import sys
from collections import defaultdict
from manifest import OUT,read

def main():
    os.environ['EXPERIMENT_OUT']=str(OUT)
    path=OUT.parent/'e345_dev_fullstack/run.py'
    ns={'__name__':'definitions_only','__file__':str(path)}
    exec(compile(path.read_text(),str(path),'exec'),ns)
    import sel as S
    rows=read(OUT.parent/'e273_select_train/cache_dev_e335ng_s.json')
    for t in rows:t['cands']=t['cands'][:7]
    core=ns['formal_candidates']('sparc',rows,S)
    base=ns['load_predictions'](OUT.parent/'e358_select_fullstack/pred_sparc_typed_select.sql',rows)
    src=OUT.parent/'e396_dev_history/history'
    work=pickle.loads((src/'work_cache.pkl').read_bytes())
    flags=read(src/'paired_sparc.json')
    by=defaultdict(list)
    for row in flags:by[row['did']].append(row['arms']['typed_select'])
    repetitions=defaultdict(list)
    for r,pred,fr in zip(core,base,flags):
        if r['tid']==0:
            repetitions[r['db'],r['q']].append(dict(did=r['did'],gold=r['gold'],submitted=pred,
                slots=[c['sql'] or '' for c in r['cands']],labels=fr['arms']['typed_select']['slots'],
                submitted_ts=fr['arms']['typed_select']['final']['ts'],
                later_correct=all(t['final']['ts'] for t in by[r['did']][1:])))
    cases=[]
    for i,(r,pred,fr) in enumerate(zip(core,base,flags)):
        assert (r['did'],r['tid'],r['db'])==(fr['did'],fr['tid'],fr['db'])
        if r['tid']!=0:continue
        arms=by[r['did']];a=arms[0]
        if a['final']['ts'] or not a['support'] or not all(t['final']['ts'] for t in arms[1:]):continue
        db=r['db'];gold=' '.join(r['gold'].strip('\t ;').split())
        def execute(sql):
            v=work.get(('execute',(sql,db)))
            if v is None:return S.exq(sql,db)
            assert not v['error']
            return v['value']
        def label(sql):
            v=work['label',('sparc',sql or 'SELECT *',gold,db)];assert not v['error']
            return v['value']['ts']
        groups=defaultdict(list);cands=[]
        for k,c in enumerate(r['cands']):
            sql=c['sql'] or '';e=execute(sql);ok=label(sql);assert ok==a['slots'][k]
            if e is not None:groups[e['sig']].append(k)
            cands.append(dict(slot=k+1,sql=sql,ts=ok))
        assert not label(pred)
        e=execute(pred); sig=e['sig'] if e else None
        ordered=sorted(groups.items(),key=lambda it:(-len(it[1]),min(it[1])))
        summary=[dict(slots=[k+1 for k in g],correct=sum(a['slots'][k] for k in g),selected=s==sig) for s,g in ordered]
        win=next((g for g in summary if g['selected']),None)
        size=len(win['slots']) if win else 0;top=len(ordered[0][1])
        if win and win['correct']:kind='mixed_selected'
        elif size==0:kind='outside_clusters'
        elif size<top:kind='below_largest'
        elif sum(len(g)==top for _,g in ordered)>1:kind='tied_largest'
        elif size>=4:kind='absolute_majority'
        else:kind='unique_plurality'
        pool=[c['sql'] for c in cands]
        twins=[dict(did=o['did'],identical_pool=pool==o['slots'],identical_submission=pred==o['submitted'],
                    submission_correct=o['submitted_ts'],later_correct=o['later_correct'],gold=o['gold'],correct_slots=[j+1 for j,v in enumerate(o['labels']) if v],
                    common_correct_slots=[j+1 for j,(x,y) in enumerate(zip(o['labels'],a['slots'])) if x and y] if pool==o['slots'] else None)
               for o in repetitions[db,r['q']] if o['did']!=r['did']]
        cases.append(dict(did=r['did'],db=db,q=r['q'],gold=gold,submitted=pred,kind=kind,clusters=summary,candidates=cands,other_identical_questions=twins))
    assert len(cases)==18
    (OUT/'cases18.json').write_text(json.dumps(cases,indent=2))
    affected={(r['db'],r['q'],tuple(c['sql'] for c in r['candidates'])) for r in cases}
    ceilings=[]
    for db,q,pool in sorted(affected):
        group=[r for r in repetitions[db,q] if tuple(r['slots'])==pool]
        baseline=sum(r['later_correct'] and r['submitted_ts'] for r in group)
        available=[sum(r['later_correct'] and r['labels'][j] for r in group) for j in range(7)]
        ceilings.append(dict(db=db,q=q,dialogs=[r['did'] for r in group],baseline=baseline,
            by_slot=available,maximum_net=max(0,max(available)-baseline)))
    (OUT/'identical_input_bounds.json').write_text(json.dumps(ceilings,indent=2))
if __name__=='__main__':main()
