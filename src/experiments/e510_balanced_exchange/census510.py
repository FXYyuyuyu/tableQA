"""Gold-free eligibility, then retrospective error/coverage opportunity counts."""
import hashlib,json,itertools
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=next(HERE.parent.glob('e498_*'));ARCH=next(HERE.parent.glob('e422_*'))
OLD=next(HERE.parent.glob('e509_*'))
def read(p):return json.loads(p.read_text())
def key(ds,did,k):return hashlib.sha256(json.dumps((510,ds,did,k)).encode()).digest()
for ds in ['sparc','cosql']:
    excluded={p.stem.split('-',1)[-1] for p in OLD.glob(ds+'-*.json')}
    r=read(BASE/f'features_train_{ds}.json')
    counts={};rows=[]
    for i,c in enumerate(r):
        if c['tid']!=1 or str(c['did']) in excluded:continue
        p=r[i-1];gs=p['g']
        if not gs or not gs[0]['base'] or gs[0]['empty'] or len(gs[0]['slots'])<2 or len(gs)<2 or len(gs[0]['slots'])<=len(gs[1]['slots']):continue
        second=next((g for g in gs[1:] if not g['empty']),None)
        if not second:continue
        h,l=[min(s,key=lambda k:key(ds,p['did'],k)) for s in (gs[0]['slots'][1:],second['slots'])]
        five=[len(set(g['slots'])-{h,l}) for g in c['g']]
        gate=sum(n>0 for n in five)>=2 and max(five)<=3
        rows.append(dict(did=c['did'],gate=gate,prior_selected=bool(p['base']),prior_low=bool(p['flags'][l]),correct=bool(c['base']),covered=any(c['flags'])))
    for name,subset in [('all',rows),('gated',[r for r in rows if r['gate']]),('stable',[r for r in rows if not r['gate']])]:
        counts[name]=dict(n=len(subset),baseline_correct=sum(v['correct'] for v in subset),missed=sum(not v['correct'] and v['covered'] for v in subset),blind=sum(not v['covered'] for v in subset),prior_selected_right_low_wrong=sum(v['prior_selected'] and not v['prior_low'] for v in subset),prior_selected_wrong_low_right=sum(not v['prior_selected'] and v['prior_low'] for v in subset))
    (HERE/f'census_{ds}.json').write_text(json.dumps(counts,indent=1));print(ds,counts)
