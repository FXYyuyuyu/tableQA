#!/usr/bin/env python3
import json,hashlib,pickle,sys
from pathlib import Path
from functools import lru_cache
from collections import Counter
from mtsql.gen.parser import extract_sql_block
from mtsql.gen.sql_guard import validate_sql,clean_sql

H=Path(__file__).resolve().parent;R=H.parents[2]
RUNS={'sparc':'e216_e055fp_firstA e318t_plan1 e147_edit e170_shapefirst_vhfollow e147_e005 e318t_a7ng e147_chainrw_v2'.split(),
      'cosql':['e326t_'+n for n in 'e055fp_lesson plan1 edit e170fix e005 a7ng chainrw'.split()]}

@lru_cache(maxsize=65536)
def check(sql,db,policy):return validate_sql(sql,R/f'data/sparc/database/{db}/{db}.sqlite',policy)

def main():
    (H/'status.json').write_text(json.dumps(dict(state='census')))
    allrows=[];summary={};inputs={}
    for ds,runs in RUNS.items():
        a=pickle.load(open(R/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl','rb'));stats=Counter();rows=[]
        traces=[]
        for run in runs:
            path=R/f'src/runs/{run}/traces.jsonl';inputs[str(path.relative_to(R))]=hashlib.sha256(path.read_bytes()).hexdigest()
            traces.append({(str(x['dialog_id']),int(x['turn_id'])):x for x in map(json.loads,path.read_text().splitlines())})
        for i,t in enumerate(a['turns']):
            for k,lookup in enumerate(traces):
                tr=lookup[(str(t['did']),int(t['tid']))]
                assert (tr['db_id'],tr['question'])==(t['db'],t['q'])
                final=(tr.get('response') or '').split('</think>')[-1]
                raw=extract_sql_block(final)
                special=bool(tr.get('assembled'))
                source=tr['pred_sql'] if special else raw
                stats['all_candidates']+=1;stats['old_correct_candidates']+=bool(a['OK'][i][k])
                if not source:
                    stats['no_extracted_source']+=1
                    if tr['pred_sql']:
                        allrows.append(dict(dataset=ds,index=i,did=str(t['did']),tid=t['tid'],db=t['db'],slot=k,source_verified=False,source=source,old_prediction=tr['pred_sql'],old_sql=t['sqls'][k],strict=None,fk=None))
                        continue
                strict=check(source,t['db'],'strict');fk=check(source,t['db'],'fk')
                stats['strict_invalid']+=not bool(strict.sql)
                stats['strict_invalid_old_correct']+=not strict.sql and bool(a['OK'][i][k])
                stats['fk_recovered']+=bool(fk.sql and not strict.sql)
                stats['fk_recovered_old_correct']+=bool(fk.sql and not strict.sql and a['OK'][i][k])
                stats['ambiguous_column']+='ambiguous column name' in strict.error
                stats['quantifier_syntax']+=not strict.sql and bool(__import__('re').search(r'\b(?:ANY|ALL|SOME)\s*\(',source,__import__('re').I))
                old=tr['pred_sql'] or ''
                stats['literal_or_structure_changed']+=clean_sql(source)!=clean_sql(old)
                stats['left_join_removed']+='LEFT JOIN' in source.upper() and 'LEFT JOIN' not in old.upper()
                stats['tail_prefix_truncated']+=bool(old and clean_sql(source).startswith(clean_sql(old)) and clean_sql(source)!=clean_sql(old))
                row=dict(dataset=ds,index=i,did=str(t['did']),tid=t['tid'],db=t['db'],slot=k,source_verified=True,assembled_source=special,
                    source=source,old_prediction=old,old_sql=t['sqls'][k],value_snapped=bool(tr.get('value_snapped')),
                    strict=dict(sql=strict.sql,error=strict.error),fk=dict(sql=fk.sql,error=fk.error,proofs=fk.repairs))
                rows.append(row);allrows.append(row)
            if i%100==0:print('CENSUS',ds,i,len(a['turns']),flush=True)
        summary[ds]=dict(stats)
    path=H/'candidates.jsonl';path.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in allrows))
    (H/'census.json').write_text(json.dumps(summary,indent=2)+'\n')
    (H/'census_freeze.json').write_text(json.dumps(dict(inputs_sha256=inputs,candidates_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),indent=2)+'\n')
    (H/'status.json').write_text(json.dumps(dict(state='census_complete',summary=summary),indent=2)+'\n');print('FINAL',summary,flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:(H/'status.json').write_text(json.dumps(dict(state='failed',error=repr(exc))));raise
