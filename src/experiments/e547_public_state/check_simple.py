from verify import H,read,sys,json
n=int(sys.argv[1]);bad=[]
for ds in ('sparc','cosql'):
    calls=read(H/f'short{n}_{ds}.json')
    prev=read(H/f'simple{n}'/f'public_{ds}.json')
    for key,row in calls.items():
        did,t=key.split('.')
        v=prev[f'{did}.{int(t)-1}']['minimal']
        a,b=[json.loads(row[k]['hint'].split('\n')[-1]) for k in ('legacy','minimal')]
        assert b.pop('previous_system_submission')==row['minimal']['previous'] and a==b
        if v!=row['minimal']['previous']:bad.append((ds,key))
print('pending',bad,flush=True)
if bad:sys.exit(1)
(H/'simple_verified').write_text(str(n))
