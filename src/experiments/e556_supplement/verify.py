from devrows import *
import pickle
w=pickle.loads((E/'e548b_public_context/eval3/work_cache.pkl').read_bytes())
case=read(H/'cases.json')[1]
j=next(i for i,(_,_,r) in enumerate(data('sparc')) if (r['did'],r['tid'])==('160',2))
for (kind,a),v in w.items():
    if kind!='robust' or a[0].split(':')[0]!='sparc' or a[1]!=j:continue
    if tuple(case['candidates'])!=a[4]:continue
    x=v['value'][case['submitted']];y=v['value'][case['candidates'][3]]
    diff=[i for i,(l,r) in enumerate(zip(x,y)) if l!=r and l is not None and r is not None]
    print(a[0],len(x),diff,str((x[0],y[0]))[:230])
    assert diff==case['probe']['different']['3']
    break
else:raise AssertionError('matching probe not found')
for ds in ['sparc','cosql']:
    samples=list(csv.DictReader((H/f'sc_{ds}.csv').open()))
    turns=list(data(ds))
    n=len(turns)
    assert len(samples)==6*n
    for i,s in enumerate(samples):
        x,y,z=turns[i%n]
        assert (s['did'],int(s['tid']),int(s['slot']))==(x['did'],x['tid'],i//n)
    print(ds,'verified',len(samples))
