import json,glob
from pathlib import Path
for p in sorted(Path(__file__).resolve().parent.glob('*blind_results.json')):
 for arm,info in json.loads(p.read_text()).items():
  if not arm.endswith(('on0','pub4','pub14')):continue
  print(arm)
  for a in ['user','rewrite','agree','added','ops','field']:
   r=info[a]
   print(a,r['turns'],r['vs_strict'],r['prefix'],r['events'] if a=='rewrite' else '')
