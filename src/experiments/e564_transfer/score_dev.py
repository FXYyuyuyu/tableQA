from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'e562_authority'))
import os
version=os.environ.get('VARIANT','blind')
from build import H,S,E,read,arms,prefix,where,six as baseline
import sys,json,pickle,collections,numpy as np
sys.path.insert(0,str(E/'e429_final_system'))
from replay import predictions,submit,scoring
root=E.parents[1]
out={}
cache=pickle.loads((S/'eval4/work_cache.pkl').read_bytes())
data=read(D/(prefix+version+'.json'))
for ds in ('sparc','cosql'):
 rows=read(where/f'paired_dev_{ds}.json')
 raw=read(E/f'e273_select_train/cache_dev_e335ng_{ds[0]}.json')
 six=predictions(where/f'pred_{ds}_{baseline}.sql',raw)
 gold=[r['gold'] for r in raw]
 byid=collections.defaultdict(list)
 for i,r in enumerate(rows):byid[r['did']].append(i)
 for arm in arms[:1]:
  vote=predictions(where/f'pred_{ds}_{arm}.sql',raw)
  selected={r['i']:r for r in data if r['ds']==ds and r['arm']==arm}
  def label(i,sql):
   r=rows[i]
   for a,z in r['sql'].items():
    if z==sql:return int(r['labels'][a]['ts'])
   g=' '.join(gold[i].strip(' ;\t').split())
   lab=cache.get(('label',(ds,sql,g,r['db'])),{}).get('value')
   if lab is None:lab=scoring.label('dev',ds,r['db'],sql,g)
   return int(lab['ts'])
  result={}
  for action in ['vote','strict','protected','no_rewrite','boost','veto','stress','relative']:
   changes=[];bad=[];flags=[];state=None;decisions=[]
   for i,r in enumerate(rows):
    if not r['tid']:state=None
    c=selected.get(i)
    default='six' if action=='pure' else 'vote'
    choice=c['actions'].get(action,default) if c else default
    sql=vote[i] if choice=='vote' else six[i]
    if choice=='target':sql=c['target']
    if choice=='other':sql=c['other']
    if c and action!='pure' and decisions[-1]!=c['prev']:bad.append(c['key'])
    db=r['db']
    y,state,_=submit(raw[i]['q'],sql,root/'data'/ds/'database'/db/(db+'.sqlite'),state)
    decisions.append(y)
    if action=='vote':assert y==r['sql'][arm]
    flags.append(label(i,y))
    if y!=r['sql'][arm]:changes.append([r['did'],r['tid'],int(r['labels'][arm]['ts']),flags[-1]])
   res=dict(qm=round(100*sum(flags)/len(rows),2),im=round(100*sum(min(flags[i] for i in g) for g in byid.values())/len(byid),2),changes=changes,prefix=bad)
   for b in [arm,baseline]:
    delta=np.array([min(flags[i] for i in g)-int(all(rows[i]['labels'][b]['ts'] for i in g)) for g in byid.values()])
    res[b]=[int(sum(delta>0)),int(sum(delta<0))]
    res[b+'_ci']=np.round(np.percentile(np.random.default_rng(562).choice(delta,size=(10000,len(delta))).mean(1)*100,[2.5,97.5]),2).tolist()
   if action=='strict':strict=flags
   if action!='vote':
    delta=[min(flags[i] for i in g)-min(strict[i] for i in g) for g in byid.values()]
    res['vs_strict']=[delta.count(1),delta.count(-1)]
    res['turns']=[sum(a>b for a,b in zip(flags,strict)),sum(a<b for a,b in zip(flags,strict))]
    res['events']=[[r['key'],r['actions'][action],strict[r['i']],flags[r['i']]] for r in selected.values() if r['actions'][action]!=r['actions']['strict']]
   result[action]=res
   if arm==arms[0] or action=='both':print(ds,arm,action,res['qm'],res['im'],res[arm],res[baseline],bad,changes if action=='both' else '',flush=True)
  out[ds+arm]=result
(D/(prefix+version+'_results.json')).write_text(json.dumps(out,indent=1))
