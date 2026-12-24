from pathlib import Path
import json,collections
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
old=H.parent/'e548b_public_context'
for ds in ('sparc','cosql'):
 calls=read(old/f'calls3_{ds}.json')
 ref={k:read(old/'requests'/ds/(c['witness']['request']+'.json'))['text'] for k,c in calls.items()}
 for name in ['on','off']:
  print(ds,name,end=' ')
  for idx in range(4):
   x=list((H/(name+str(idx))).glob(ds+'_*.json'))
   print((len(x),sum(read(p)['text']==ref[p.stem.split('_')[-1]] for p in x)),end=' ')
  print()
