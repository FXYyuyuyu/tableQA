#!/usr/bin/env python3
"""Replay e345 from a separate cache copy and export inference-stage attribution."""
import os,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
os.environ.update(EXPERIMENT_OUT=str(H),EXPERIMENT_MODES='baseline,signature,candidate,repair_coverage')
if not (H/'work_cache.pkl').exists():shutil.copy2(R/'src/experiments/e345_dev_fullstack/work_cache.pkl',H/'work_cache.pkl')
source=(R/'src/experiments/e345_dev_fullstack/run.py').read_text()
source=source.replace("            status.update(state=stage,stage_total=len(missing),stage_done=0);save()","            if missing: raise RuntimeError(f'Attribution must only reuse frozen e345 evidence: {stage} {len(missing)}')\n            status.update(state=stage,stage_total=len(missing),stage_done=0);save()")
source=source.replace("    report=dict(protocol='e345_dev_fullstack',datasets={})",'''    stage_dump={}
    for ds,d in data.items():
        stage_dump[ds]=[]
        for i,t in enumerate(d['rows']):
            arms={}
            for mode in plans[ds]:
                p=plans[ds][mode][i]
                arms[mode]=dict(core=p['core_ch']['sql'],proxy=p['ch']['sql'],representative=d['outputs'][mode][i],final=d['final'][mode][i],winner_members=[dict(slot=c['slot'],sql=c['sql']) for c in (p['mem'] or [])],pool=[dict(slot=c['slot'],sql=c['sql']) for c in p['t']['cands']])
            stage_dump[ds].append(dict(index=i,did=t['did'],tid=t['tid'],db=t['db'],q=t['q'],arms=arms))
    (HERE/'stages.json').write_text(json.dumps(stage_dump,ensure_ascii=False,indent=2)+'\\n')
    status.update(state='complete',note='Frozen evidence replay, no new labels');save()
    return
    report=dict(protocol='e345_dev_fullstack',datasets={})''')
exec(compile(source,str(R/'src/experiments/e345_dev_fullstack/run.py'),'exec'),{'__name__':'__main__','__file__':str(R/'src/experiments/e345_dev_fullstack/run.py')})
