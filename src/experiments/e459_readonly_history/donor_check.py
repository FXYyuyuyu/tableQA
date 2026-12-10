"""Post-hoc attribution at the first full-SQL read, before the two inputs have diverged."""
from collections import Counter
from pathlib import Path
import json,sys
H=Path(__file__).resolve().parent;E=H.parent
sys.path.insert(0,str(E/'e434_field_roles'))
from score_experiments import trial
trial.SETDIRS.extend(E/e/'suite_extra' for e in ('e436_display_history','e437_sort_contract','e438_rowset_generation'))
def main():
    out={}
    for ds in ('sparc','cosql'):
        rows={(r['did'],r['tid']):r for r in trial.di.read(H/f'paired_{ds}.json')}
        by={}
        for d in trial.di.read(H/f'panel_mirror_{ds}.json'):
            did=d['did'];db=d['db']
            for j in range(1,len(d['qs'])):
                r=rows[did,j];ev=r['input']['sql']
                if not ev or 'executed_SQL' not in ev[-1]:continue
                prev=rows[did,j-1]
                assert prev['arms']['shared']['candidates']==prev['arms']['sql']['candidates']
                assert r['input']['shared']==[ev[0],{k:v for k,v in ev[1].items() if k!='executed_SQL'}]
                good=trial.labels(('train',ds,db,ev[-1]['executed_SQL'],prev['gold']))[1]['ts']
                c=by.setdefault(str(good),Counter());c['n']+=1
                for name,field in [('slot','slot'),('system','labels')]:
                    a,b=r[field]['sql']['ts'],r[field]['shared']['ts'];c[name+'_win']+=a and not b;c[name+'_loss']+=b and not a
                break
        out[ds]=by
    trial.di.write(H/'donor_check.json',out)
if __name__=='__main__':main()
