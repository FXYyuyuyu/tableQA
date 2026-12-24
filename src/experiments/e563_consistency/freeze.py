"""Extract before scoring. A rewrite supplies a claim, not independent confirmation."""
from pathlib import Path
import re,sys,json,collections
from functools import lru_cache
from sqlglot import exp,parse_one
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'e562_authority'))
from build import H,S,E,prefix,scale,read,step
@lru_cache(None)
def records(ds):
 return read(E/f'e552_scale/calls_{scale}_{step}_{ds}.json' if scale!='8' else S/f'calls4_{ds}.json')
def rewrite(r):
 ds,k,a=r['ds'],r['key'],r['arm']
 if a=='witness' or scale!='8':
  x=records(ds)[k]['witness'];assert x['sql']==r['pac'];text=x['response']
 else:
  p=S/f'roll4_{ds}_{a}_{k}.json'
  text=read(p)['result']['choices'][0]['message']['content'] if p.exists() else read(S/a/f'{ds}_{k}.json')['text']
  text=text.split('</think>')[-1] if '<think>' not in text or '</think>' in text else ''
 m=re.search(r'(?im)^\s*SELF-CONTAINED\s*:\s*(.+)$',text)
 return m[1].strip() if m else ''
def words(text):
 return set(re.findall(r'[a-z]+|[0-9]+',text.lower()))
def mentions(q,y):
 return bool(y and re.search(r'(?<!\w)'+re.escape(y)+r'(?!\w)',q,re.I))
@lru_cache(None)
def facts(s):
 try:t=parse_one(s,read='sqlite')
 except Exception:return None
 if not isinstance(t,exp.Select):return None
 out=set()
 for e in t.expressions:
  for col in e.find_all(exp.Column):out.update(words(col.name))
 lit={v.name.lower() for v in t.find_all(exp.Literal) if v.find_ancestor(exp.Where,exp.Having)}
 f={'ordered':bool(t.args.get('order')),'group':bool(t.args.get('group')),'distinct':bool(t.args.get('distinct')),'star':any(x.is_star for x in t.expressions)}
 for k,typ in [('count',exp.Count),('avg',exp.Avg),('sum',exp.Sum)]:
  f[k]=any(x.find(typ) is not None for x in t.expressions)
 return out,lit,f
def claims(s):
 q=s.lower()
 pats={'count':r'\b(how many|count of|total number of)\b','avg':r'\b(average|mean)\b','sum':r'\b(sum of|summed)\b','ordered':r'\b(ordered by|order by|sorted by|ascending|descending|alphabetically)\b','group':r'\b(each|per|for every)\b','distinct':r'\b(unique|distinct|without duplicates)\b','star':r'\b(all (the )?(details|information|columns|fields))\b'}
 return {k for k,p in pats.items() if re.search(p,q)}
def outputs(s):
 h=re.split(r'\b(where|with|whose|from|having|who|which have|ordered by|sorted by|that|for|of|by)\b',s.lower())[0]
 return {x.rstrip('s') for x in words(h) if len(x)>2} - set('what how many which list give show tell only all those their them name_of please these return get can the provide display number different each average distinct unique also and'.split())
def delta(r,other,text):
 prev,left,right=map(facts,[r['prev'],r['base'],other])
 if not left or not right or not text:return {}
 diff={}
 for k in claims(text):
  if left[2][k]!=right[2][k]:diff[k]=int(right[2][k])*2-1
 for lit in left[1]^right[1]:
  if mentions(text,lit) and (mentions(r['q'],lit) or (prev and lit in prev[1])):
   diff['literal/'+lit]=1 if lit in right[1] else -1
 x,y=({c.rstrip('s') for c in f[0]} for f in [left,right])
 for col in outputs(text)&(x^y):
  diff['output/'+col]=1 if col in y else -1
 return diff
def decide(r):
 sc=rewrite(r);r['rewrite']=sc
 q=r['q'].split('|')[-1]
 r['audit']={}
 def decision(mode):
  cand=r['vote'] if r['b']!=r['a'] or r['vote']!=r['base'] else r['target']
  if not cand:return 'vote'
  proposals=[]
  for sql in [cand,r['pac']]:
   u=delta(r,sql,q);v=delta(r,sql,sc)
   claims_by_mode={'user':u,'rewrite':v,'agree':{k:l for k,l in u.items() if v.get(k)==l},'added':{k:l for k,l in v.items() if k not in u}}
   if mode=='ops':
    proposals.append({k:l for k,l in v.items() if not k.startswith('output/')})
   elif mode=='field':
    proposals.append({k:l for k,l in v.items() if k.startswith('output/')})
   else:proposals.append(claims_by_mode[mode])
  ok={k:l for k,l in proposals[0].items() if proposals[1].get(k)==l}
  r['audit'][mode]=ok
  if len(set(ok.values()))!=1:return 'vote'
  if mode!='user' and any(x!=next(iter(ok.values())) for x in delta(r,cand,q).values()):return 'vote'
  if next(iter(ok.values()))<0 and r['vote']!=r['base']:return 'six'
  if next(iter(ok.values()))>0 and r['a']==r['b'] and r['c']>=0 and r['a']>=0 and r['c']!=r['a'] and r['target'] and cand==r['target']:return 'target'
  return 'vote'
 prior=r['actions']['both']
 r['actions']={'strict':prior}
 for mode in ['user','rewrite','agree','added','ops','field']:
  x=decision(mode)
  r['actions'][mode]=x if prior=='vote' else prior
 
if __name__=='__main__':
 data=read(H/(prefix+'strict.json'))
 for r in data:decide(r)
 (D/(prefix+'blind.json')).write_text(json.dumps(data,indent=1))
 print(scale,collections.Counter((r['ds'],r['arm'],bool(r['rewrite'])) for r in data))
