"""Census of candidate hand-off turns if the gate is evaluated after every prefix."""
import hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def rank(ds,did,k):
    return hashlib.sha256(json.dumps((510,ds,did,k)).encode()).digest()
out={}
for split in ('train','dev'):
    for ds in ('sparc','cosql'):
        fs=json.loads(next(HERE.parent.glob(f'e498*/features_{split}_{ds}.json')).read_text())
        rows=[]
        for i,r in enumerate(fs):
            if not r['tid']:continue
            prev=fs[i-1];gs=prev['g']
            if len(gs)<2 or not gs[0]['base'] or gs[0]['empty'] or len(gs[0]['slots'])<=len(gs[1]['slots']):continue
            runner=next((g for g in gs[1:] if not g['empty']),None)
            if not runner:continue
            h,l=[min(s,key=lambda k:rank(ds,r['did'],k)) for s in [gs[0]['slots'][1:],runner['slots']]]
            c=next((g for g in r['g'] if l in g['slots']),None)
            if not c:continue
            voters=set(c['slots'])-{h};different=set(k for g in gs if g!=runner for k in g['slots'])
            if len(voters)>3 or not voters&different:continue
            rows.append(dict(did=r['did'],tid=r['tid'],correct=r['base'],pool=any(r['flags']),donor=r['flags'][l]))
        snap={}
        for name,subset in [('all',rows),('later',[r for r in rows if r['tid']>1])]:
            snap[name]=dict(turns=len(subset),dialogues=len({r['did'] for r in subset}),already_right=sum(r['correct'] for r in subset),missed=sum(not r['correct'] and r['pool'] for r in subset),blind=sum(not r['correct'] and not r['pool'] for r in subset),donor_correct_when_missed=sum(not r['correct'] and r['donor'] for r in subset))
        out[split,ds]=snap;print(split,ds,snap)
(HERE/'opportunities.json').write_text(json.dumps({f'{s}_{d}':v for (s,d),v in out.items()},indent=1))
