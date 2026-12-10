"""Count previous submission vs leading-representative failures separately."""
from belief import H,X,inputs,groups,write,Counter,sys
def audit(ds):
    c=Counter();last=None
    for r,_ in inputs(ds):
        if r['tid'] and last:
            one,two,submitted=last
            for name,status in [('representative',not one and two),('submitted',not submitted and two),('both',not one and not submitted and two)]:
                if status:
                    c[name]+=1
                    c[name+'_covered_wrong']+=int(not r['base'] and any(r['correct']))
        gs=groups(ds,r['db'],r['sqls'])
        last=(r['correct'][gs[0][0]],r['correct'][gs[1][0]],r['base']) if len(gs)>1 else None
    write(H/f'opportunity_{ds}.json',c)
if __name__=='__main__':audit(sys.argv[1])
