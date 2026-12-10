#!/usr/bin/env python3
"""Freeze trigger-only first-turn jobs; reuse mathematically identical other turns."""
import hashlib
import json
import os
import sys
from pathlib import Path

import yaml

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'src'))
from matched_resources import retrieve,BANK


def main():
    plan=dict(protocol='stage_content_v1',bank_sha256=hashlib.sha256((ROOT/BANK).read_bytes()).hexdigest(),
              note='Only first turns. Untriggered first turns reuse P0 exactly; changed and control triggers both regenerated.', datasets={})
    for ds,tag,source,port in [('sparc','s','e216_e055fp_firstA',8017),('cosql','t','e326t_e055fp_lesson',8018)]:
        rows=[x for x in map(json.loads,(ROOT/f'src/runs/{source}/traces.jsonl').read_text().splitlines()) if int(x['turn_id'])==0]
        keys={str(x['dialog_id']) for x in rows}
        if len(keys)!=len(rows):raise RuntimeError('duplicate source')
        hits={str(x['dialog_id']):retrieve(x['db_id'],'',x['question']) for x in rows}
        active={k for k,v in hits.items() if v}
        plan['datasets'][ds]=dict(tag=tag,source=source,total=len(rows),regenerate=len(active),port=port,
            triggers={k:[b['key'] for b in hits[k]] for k in sorted(active,key=int)})
        for arm in ('match','control'):
            name=f'e341{tag}_ft_{arm}'
            out=ROOT/'src/runs'/name
            if out.exists():raise RuntimeError(f'Refusing to overwrite {out}')
            out.mkdir()
            reused=[dict(x,n_turns=1,latency_s=0.0,e341_provenance=dict(source_run=source,source_latency_s=x.get('latency_s'),kind='unchanged_first_turn_reuse'))
                    for x in rows if str(x['dialog_id']) not in active]
            (out/'traces.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in reused))
            cfg=yaml.safe_load((ROOT/f'src/runs/{source}/config.yaml').read_text())
            cfg.update(run_name=name,first_turn_only=True,max_dialogs=0,n_workers=4,
                       base_url=f'http://localhost:{port}/v1',retrieval_exclude_same_db=True)
            path=HERE/'cfg'/f'{tag}_{arm}.yaml'
            path.parent.mkdir(exist_ok=True)
            path.write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False))
    (HERE/'matched_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2))
    print({ds:(p['regenerate'],p['total']) for ds,p in plan['datasets'].items()})


if __name__=='__main__':main()
