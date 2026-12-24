"""Memoize only identical full dialogue inputs. The selector keeps per-dialogue ledgers."""
def memo(source):
 before="""                plan=[]
                for i,t in enumerate(table):
                    info={};"""
 after="""                plan=[]
                from itertools import groupby
                store=HERE.parent/'plans'
                store.mkdir(exist_ok=True)
                import hashlib
                for dlg,indices in groupby(range(len(table)),lambda j:table[j]['did']):
                  js=list(indices)
                  query=(ds,js,mode if mode=='baseline' else mode=='archive',table[js[0]:js[-1]+1],core[js[0]:js[-1]+1])
                  key=hashlib.sha256(repr(query).encode()).hexdigest()
                  f=store/(key+'.pkl')
                  if f.exists():
                    plan.extend(pickle.loads(f.read_bytes()))
                    continue
                  if mode!='baseline':ps.index=cs.index=js[0]
                  for i in js:
                    t=table[i]
                    info={};"""
 assert source.count(before)==1
 source=source.replace(before,after)
 return source.replace('                plans[ds][mode]=plan',"""                  f.write_bytes(pickle.dumps(plan[js[0]:js[-1]+1]))
                plans[ds][mode]=plan
                print('planned',ds,mode,flush=True)""")
