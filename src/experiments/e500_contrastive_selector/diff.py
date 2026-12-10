"""Oriented minimal-SQL-difference evidence. Compress unchanged syntax in both directions."""
import re,sys,json,difflib
from pathlib import Path
H=Path(__file__).resolve().parent
def tokens(s):
    return re.findall(r"'[^']*'|\"[^\"]*\"|[\w]+|[^\s\w]", s.lower())
def differences(x,y):
    a,b=tokens(x),tokens(y);seq=difflib.SequenceMatcher(None,a,b,autojunk=False)
    def view(which):
        out=[]
        for op,i,j,k,l in seq.get_opcodes():
            if op=='equal':continue
            seq0,lo,hi=(a,i,j) if which==0 else (b,k,l)
            # Include a local antecedent/operator even for deletions.
            out.append(' '.join(seq0[max(0,lo-2):lo])+' [ '+(' '.join(seq0[lo:hi]) or 'omitted')+' ]')
        return ' ; '.join(out)
    return view(0),view(1)
def build(no_probe=False):
    from encode import dataset
    texts=[];meta=[]
    for sp,ds,r in dataset():
        opts=r['choices'];rr=[]
        for j in range(1,len(opts)):
            a,b=opts[0],opts[j];da,db=differences(a['sql'],b['sql'])
            ea,eb=[c['evidence'] for c in (a,b)]
            if no_probe:ea,eb=ea.partition('; reduced ')[0],eb.partition('; reduced ')[0]
            def outcome(e):return e.partition('; original ')[2]
            prior='Earlier question: '+r['history'][-1][:180]
            question=r['q'][:260]+' '+prior
            for own,other,ev,against in [(da,db,ea,eb),(db,da,eb,ea)]:
                cmp='same' if outcome(ev)==outcome(against) else 'different'
                text='THIS '+own[:210]+' . OTHER '+other[:150]+' . '+ev+' . result comparison '+cmp+' . Previous SQL '+r['prior'][:150]
                texts.append((question,text))
            def votes(e):return int(e.split()[1].rstrip(';'))
            rr.append([j,len(texts)-2,votes(ea),votes(eb),int(outcome(ea)==outcome(eb))])
        meta.append(rr)
    (H/('pair_noprobe.json' if no_probe else 'pair_index.json')).write_text(json.dumps(meta))
    return texts
if __name__=='__main__':
    from encode import encode
    bare='--no-probe' in sys.argv
    encode('noprobe' if bare else 'diff',build(bare))
