from generate547 import *
from state547 import hint
step=int(sys.argv[1]);bad=[]
for ds in ('sparc','cosql'):
    calls=g.read(H/f'conditional{step}_{ds}.json')
    prior=g.read(H/f'gate{step}'/f'public_{ds}.json')
    plan=g.read(E/'e546_public_p7'/f'plan_dev_{ds}.json')
    for k,arms in calls.items():
        did,t=k.split('.')
        obs=g.read(H/'observations'/ds/(k+'.json'))
        for a,r in arms.items():
            msg=hint(ds,plan[did]['db'],prior[f'{did}.{int(t)-1}'][a],obs,a)
            if '"comparison":"unresolved"' in msg:msg=''
            if msg!=r['hint']:bad.append((ds,k,a))
print('conditional mismatches',bad)
if bad:sys.exit(1)
(H/'gate_verified').write_text(str(step))
