#!/usr/bin/env python3
"""Supplement missing submission cells; selection evidence must be cached."""
import os
import shutil
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
os.environ.update(EXPERIMENT_OUT=str(H), EXPERIMENT_MODES='baseline,signature,candidate')
if not (H/'work_cache.pkl').exists():
    shutil.copy2(R/'src/experiments/e345_dev_fullstack/work_cache.pkl', H/'work_cache.pkl')
source = (R/'src/experiments/e345_dev_fullstack/run.py').read_text()


def replace_once(old, new):
    global source
    assert source.count(old) == 1, (old[:100], source.count(old))
    source = source.replace(old, new)


replace_once("            status.update(state=stage,stage_total=len(missing),stage_done=0);save()", """            if missing and stage!='official_six_metrics':
                raise RuntimeError(f'Frozen selection evidence missing: {stage} {len(missing)}')
            status.update(state=stage,stage_total=len(missing),stage_done=0);save()""")
replace_once("                    out[i]=p['core_ch']['sql']", """                    out[i]=p['core_ch']['sql']
                    # Track the exact selected identity, never invert normalized SQL.
                    p['surface_origin']=dict(layer='core',slot=p['core_ch']['slot'])
                    p['surface_original']=d['formal'][i]['cands'][p['core_ch']['slot']]['sql']
                    if p['t']['q'].strip()=='* I have left the chat *':
                        p['surface_original']=out[i]""")
replace_once("                        out[i]=S.stage2(best,db,ctx=p['t'].get('ctx'))['sql']", """                        rep_chosen=S.stage2(best,db,ctx=p['t'].get('ctx'))
                        out[i]=rep_chosen['sql']
                        p['surface_origin']=dict(layer='proxy',slot=rep_chosen['slot'])
                        p['surface_original']=d['rows'][i]['cands'][rep_chosen['slot']]['sql']""")
replace_once("        # Import only the definitions: existing script's CLI tail must not run.", """        surface_events=[]
        for ds,d in data.items():
            d['outputs']['signature_submit_norm']=[normal(s) for s in d['outputs']['signature']]
            restored=list(d['outputs']['candidate'])
            for i in affected[ds]:
                p=plans[ds]['candidate'][i]
                restored[i]=p['surface_original']
                surface_events.append(dict(dataset=ds,index=i,did=p['t']['did'],tid=p['t']['tid'],
                    db=p['t']['db'],origin=p['surface_origin'],selected_view=d['outputs']['candidate'][i],
                    original_surface=restored[i]))
            d['outputs']['candidate_submit_original']=restored
        (HERE/'surface_origins.jsonl').write_text(''.join(json.dumps(e,ensure_ascii=False)+'\\n' for e in surface_events))
        # Import only the definitions: existing script's CLI tail must not run.""")
# New outputs do not change any selection plan. Include them only in reporting.
replace_once("    report=dict(protocol='e345_dev_fullstack',datasets={})", """    for ds,d in data.items():
        for anchor in ['baseline','signature','candidate']:
            expected=ROOT/f'src/experiments/e345_dev_fullstack/pred_{ds}_{anchor}.sql'
            assert (HERE/f'pred_{ds}_{anchor}.sql').read_bytes()==expected.read_bytes(),(ds,anchor)
    MODES.extend(['signature_submit_norm','candidate_submit_original'])
    report=dict(protocol='e359_selection_view_cross_submission_surface__exploratory_attribution',datasets={})""")
__file__ = str(R/'src/experiments/e345_dev_fullstack/run.py')
exec(compile(source, __file__, 'exec'), globals())
