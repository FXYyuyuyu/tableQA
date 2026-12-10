import collections,hashlib,json,re,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];sys.path.insert(0,str(R/'src'))
from mtsql.data.loader import load_dialogues
from mtsql.gen.parser import extract_sql_block
RUNS={
 ('sparc','train'):'e216_e055fp_firstA e318t_plan1 e147_edit e170_shapefirst_vhfollow e147_e005 e318t_a7ng e147_chainrw_v2'.split(),
 ('cosql','train'):'e326t_e055fp_lesson e326t_plan1 e326t_edit e326t_e170fix e326t_e005 e326t_a7ng e326t_chainrw'.split(),
 ('sparc','dev'):'e316r_e215d_e055fp_lessonfirst e318d_plan1 e316r_e139_edit e316r_e224d_e170_fix e316r_e139_e005 e313d_p5 e316r_e142_chainrw_bankv2'.split(),
 ('cosql','dev'):'e316c_e055fp_lesson e318c_plan1 e316c_edit e316c_e170fix e316c_e005 e318c_a7ng e316c_chainrw'.split()}
def final_sql(response):
 if '<think>' in response and '</think>' not in response:return ''
 text=re.sub(r'(?is)<think>.*?</think>','',response);text=re.sub(r'(?is)^.*</think>','',text)
 return extract_sql_block(text)
def main():
 census=[json.loads(l) for l in (H.parent/'e367_pool_reflection/census.jsonl').read_text().splitlines()];out=[];events=[];manifest={};snap=[]
 for (ds,split),runs in RUNS.items():
  if split=='train':expected={(str(t['did']),int(t['tid'])):(t['db'],t['q']) for t in census if t['dataset']==ds}
  else:expected={(str(i),j):(d['database_id'],t['utterance']) for i,d in enumerate(load_dialogues(ds,split)) for j,t in enumerate(d['interaction'])}
  lengths=collections.Counter(k[0] for k in expected)
  for slot,run in enumerate(runs):
   p=R/'src/runs'/run/'traces.jsonl';rows=list(map(json.loads,p.read_text().splitlines()));manifest[str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest();seen=collections.Counter();s=collections.Counter();bad=[]
   for x in rows:
    key=(str(x['dialog_id']),int(x['turn_id']));seen[key]+=1
    if key not in expected or expected[key]!=(x['db_id'],x['question']) or x['n_turns']!=lengths.get(key[0]):bad.append(key)
    raw=final_sql(x.get('response',''));pred=x.get('pred_sql') or '';tag=bool(re.search(r'</query>\s*$',raw,re.I));s['turns']+=1;s['empty_committed']+=not bool(pred.strip());s['terminal_query_tag']+=tag;s['empty_with_tag']+=tag and not bool(pred.strip());s['value_snapped_flag']+=bool(x.get('value_snapped'))
    if tag or not pred.strip():events.append(dict(dataset=ds,split=split,run=run,slot=slot,did=key[0],tid=key[1],db=x['db_id'],q=x['question'],raw=raw,pred=pred,terminal_query_tag=tag))
    if x.get('value_snapped'):snap.append(dict(dataset=ds,split=split,run=run,slot=slot,did=key[0],tid=key[1],db=x['db_id'],q=x['question'],gold=x['gold'],raw=raw,pred=pred))
   missing=sorted(set(expected)-seen.keys());extra=sorted(seen.keys()-set(expected));dupes=[k for k,n in seen.items() if n!=1]
   result=dict(dataset=ds,split=split,run=run,slot=slot,expected_turns=len(expected),expected_dialogues=len(lengths),counts=dict(s),missing=missing,extra=extra,duplicates=dupes,identity_errors=bad);out.append(result);print(ds,split,slot,dict(s),'missing',len(missing),'identity',len(bad),flush=True)
 (H/'baseline_integrity.json').write_text(json.dumps(dict(runs=out,events=events),ensure_ascii=False,indent=2)+'\n');(H/'snap_flagged.json').write_text(json.dumps(snap,ensure_ascii=False,indent=2)+'\n');(H/'baseline_sources.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':main()
