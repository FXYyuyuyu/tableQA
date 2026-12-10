"""Post-completion cache-only first-turn strata and own-history outcome analysis."""
import json,pickle,time
from pathlib import Path
H=Path(__file__).resolve().parent.parent;R=H.parents[2]
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return {}
def analyze(ds):
 meta={(x['did'],int(x['tid'])):x for x in map(json.loads,(R/'src/experiments/e367_pool_reflection/census.jsonl').read_text().splitlines()) if x['dataset']==ds}
 rows=list(map(json.loads,(H/f'dialogs_{ds}.jsonl').read_text().splitlines()));cache=pickle.loads((H/'candidate_cache.pkl').read_bytes());by={};strata={}
 for d in rows:
  did=str(d['did']);t0=meta[did,0];strata[did]='pool_all_wrong' if t0['all_wrong'] else ('pool_has_answer_winner_wrong' if not t0['winner_ok'] else 'winner_correct')
  by[did]={a:[] for a in ['p0_control','p0_first','p6_control','p6_first']}
  for t in d['turns']:
   target=meta[did,int(t['tid'])]
   for a,tr in t['arms'].items():
    p=cache[ds,tr['committed_sql'],target['gold'],d['db']];assert not p['error'];v=p['value'];by[did][a].append(bool(v['labels'][v['sql']]['normal']['ts']))
 out=dict(dataset=ds,split='train',definition='Own-chain TS flags; first/follow are QM, not dialogue IM. Conditioning on first-turn outcome is descriptive, not an independent causal estimate.',hosts={})
 for host in ['p0','p6']:
  ctl=host+'_control';new=host+'_first';first={};cascade={}
  for group in ['pool_all_wrong','pool_has_answer_winner_wrong','winner_correct']:
   ids=[did for did in by if strata[did]==group];first[group]=dict(n=len(ids),control_correct=sum(by[d][ctl][0] for d in ids),new_correct=sum(by[d][new][0] for d in ids),wins=sum(by[d][new][0] and not by[d][ctl][0] for d in ids),losses=sum(by[d][ctl][0] and not by[d][new][0] for d in ids))
  for label,condition in [('first_fixed',lambda a,b:b and not a),('first_damaged',lambda a,b:a and not b),('first_correct_both',lambda a,b:a and b),('first_wrong_both',lambda a,b:not a and not b)]:
   ids=[did for did in by if condition(by[did][ctl][0],by[did][new][0])];cf=[x for d in ids for x in by[d][ctl][1:]];nf=[x for d in ids for x in by[d][new][1:]]
   cascade[label]=dict(dialogues=len(ids),follow_turns=len(cf),control_follow_correct=sum(cf),new_follow_correct=sum(nf),follow_wins=sum(b and not a for a,b in zip(cf,nf)),follow_losses=sum(a and not b for a,b in zip(cf,nf)),control_complete_dialogues=sum(all(by[d][ctl]) for d in ids),new_complete_dialogues=sum(all(by[d][new]) for d in ids),dialogue_ids=ids)
  out['hosts'][host]=dict(first_strata=first,cascade=cascade)
 (H/f'cascade_audit_{ds}.json').write_text(json.dumps(out,indent=2)+'\n')
def main():
 done=set()
 while True:
  for ds in ['sparc','cosql']:
   if ds not in done and (H/f'report_{ds}.json').exists() and read(H/f'evaluation_status_{ds}.json').get('state')=='complete':analyze(ds);done.add(ds)
  state=read(H/'workflow_status.json').get('state','')
  if state.startswith('complete') or state=='failed':break
  time.sleep(30)
if __name__=='__main__':main()
