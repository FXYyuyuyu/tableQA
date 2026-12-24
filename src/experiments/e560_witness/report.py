from audit import H,E,D,read,pk,collections
import json,numpy as np
import sys
full="--full" in sys.argv
if full:assert len(list((H/"calls").glob("*.json")))==681
frozen=read(H/'frozen.json')
cache=pk(D/'qall_0/work_cache.pkl')
report={}
for ds in ['sparc','cosql']:
 for k in ['4','8','14']:
  rows=read(D/f'qall_0/paired_dev_{ds}.json')
  arm='six'+k
  core=pk(E/'e553_direct'/f'{ds}.pkl')[0] if k=='8' else pk(D/f'private_{k}_{ds}.pkl')[1]
  ok=[int(a['labels'][arm]['ts']) for a in rows]
  errors=collections.Counter(a['did'] for a,b in zip(rows,ok) if not b)
  tally=collections.Counter()
  cases=[r for r in frozen if r['ds']==ds and r['k']==k]
  switched=[ok.copy() for _ in range(3)]
  for r in cases:
   i=r['i'];a=rows[i];y=a['coverage'][arm];d=r['d']
   for tag,slots in [('same',r['others']),('cached',r['checked']),('witness',[x for x,z in r['pairs']]),('chosen',[x for x,z in r['pairs'][:1]])]:
    if not slots:continue
    tally[tag]+=1
    if not ok[i] and any(y[x] for x in slots):
     tally[tag+'_win']+=1
     if errors[d]==1:tally[tag+'_rescue']+=1
    if ok[i] and any(not y[x] for x in slots):
     tally[tag+'_loss']+=1
     if not errors[d]:tally[tag+'_risk_'+d]=1
   if not r['pairs']:continue
   x=r['pairs'][0][0]
   assert cache['label',(ds,r['b'],core[i]['gold'],r['db'])]['value']['ts']==y[x]
   if k!='8':continue
   for s in range(3 if full else 2):
    path=H/'calls'/f'{ds}-{i}-{s}.json'
    if path.exists():
     v=read(path)
     tally[str(s)+'_'+v.get('decision','change' if v.get('change') else 'keep')]+=1
     if v['switch']:
      switched[s][i]=int(y[x]);tally[str(s)+'_switch']+=1
  for tag in ['same','cached','witness','chosen']:
   keys=[x for x in tally if x.startswith(tag+'_risk_')]
   tally[tag+'_risk']=len(keys)
   for x in keys:del tally[x]
  print(ds,k,*(f"{t}="+','.join(str(tally[t+f]) for f in ('','_win','_loss','_rescue','_risk')) for t in ('same','cached','witness','chosen')))
  report[ds+k]=dict(stats=tally)
  if k!='8' or not tally['0_A']:continue
  assert all(sum(tally[str(s)+'_'+z] for z in ['A','B','UNKNOWN','INVALID'])==tally['chosen'] for s in [0,1])
  def pair(left,right):
   dif=collections.defaultdict(list)
   for a,b,c in zip(rows,left,right):dif[a['did']].append((b,c))
   q=np.array([sum(b-c for b,c in g) for g in dif.values()])
   im=np.array([min(b for b,c in g)-min(c for b,c in g) for g in dif.values()])
   inds=np.random.default_rng(560).integers(0,len(im),(10000,len(im)))
   size=np.array(list(map(len,dif.values())))
   return dict(qm=[sum(b>c for b,c in zip(left,right)),sum(b<c for b,c in zip(left,right))],im=[int(sum(im>0)),int(sum(im<0))],im_ci=np.round(np.percentile(im[inds].mean(1)*100,[2.5,97.5]),2).tolist(),qm_ci=np.round(np.percentile(q[inds].sum(1)*100/size[inds].sum(1),[2.5,97.5]),2).tolist())
  for label,l,b in [('plain',switched[0],ok),('probe',switched[1],ok),('probe-plain',switched[1],switched[0]),('conservative',switched[2],ok)]:
   if not full and label=='conservative':continue
   res=pair(l,b);report[ds+k][label]=res;print(label,res)
(H/('summary.json' if full else 'results.json')).write_text(json.dumps(report,indent=2))
