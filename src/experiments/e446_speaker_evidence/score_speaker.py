from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
BASE=EXPS/'e442_evidence_delta'
sys.path.insert(0,str(EXPS/'e434_field_roles'))
from score_experiments import trial,comparison
read,write=trial.di.read,trial.di.write

def main():
    trial.SETDIRS.extend(EXPS/f/'suite_extra' for f in ('e436_display_history','e437_sort_contract','e438_rowset_generation'))
    out={}
    for ds in ('sparc','cosql'):
        out[ds]={}
        for level in ('chain','pool'):
            original=read(BASE/f'paired_{level}_{ds}.json')
            if level=='chain':
                fresh=[r for p in (HERE/'dialogs').glob(f'mirror-{ds}-*.json') for r in read(p)]
            else:
                fresh=read(HERE/f'pool_{ds}.json')
            idx={(r['did'],r['tid']):r for r in fresh}
            assert len(idx)==len(original)
            changed=[]
            for r in original:
                p=idx[r['did'],r['tid']]
                assert r['q']==p['q'] and r['arms']['shared']['sql']==p['arms']['shared']['sql']
                sql=p['arms']['speaker']['sql']
                if r['arms']['shared']['sql']==sql:
                    lab=r['labels']['shared']
                else:
                    lab=trial.labels(('train',ds,r['db'],sql,r['gold']))[1]
                    changed.append(dict(did=r['did'],tid=r['tid'],q=r['q'],old=r['labels']['shared'],new=lab))
                r['labels']['speaker']=lab
            out[ds][level]=dict(vs_shared=comparison(original,'speaker','shared'),vs_original=comparison(original,'speaker','archive' if level=='pool' else 'plain'),changes=changed)
    write(HERE/'report.json',out)
if __name__=='__main__':
    main()
