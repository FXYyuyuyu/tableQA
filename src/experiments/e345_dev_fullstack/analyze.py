#!/usr/bin/env python3
"""Database uncertainty, exact paired tests, depth and reproducible metric inputs."""
import json
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from run import load_predictions

ROOT=Path(__file__).resolve().parents[3]


def main():
    out=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
    report=json.loads((out/'report.json').read_text())
    cache=pickle.loads((out/'work_cache.pkl').read_bytes())
    for ds,tag in [('sparc','s'),('cosql','c')]:
        rows=json.loads((ROOT/f'src/experiments/e273_select_train/cache_dev_e335ng_{tag}.json').read_text())
        db_by_did={str(t['did']):t['db'] for t in rows};flags_by_mode={};di_by_mode={}
        for mode,item in report['datasets'][ds].items():
            if 'metrics' not in item:continue
            sqls=load_predictions(out/f'pred_{ds}_{mode}.sql',rows)
            flags=[cache[('label',(ds,s or 'SELECT *',' '.join(t['gold'].strip('\t ;').split()),t['db']))]['value'] for t,s in zip(rows,sqls)]
            flags_by_mode[mode]=flags
            bydid=defaultdict(list)
            for t,f in zip(rows,flags):bydid[str(t['did'])].append(f)
            di_by_mode[mode]={did:{k:all(f[k] for f in fs) for k in ['em','ts','ex']} for did,fs in bydid.items()}
            depth=defaultdict(list)
            for t,f in zip(rows,flags):depth[min(int(t['tid']),4)].append(f)
            item['by_depth']={str(k):dict(n=len(fs),**{m:100*sum(f[m] for f in fs)/len(fs) for m in ['em','ts','ex']}) for k,fs in depth.items()}
            (out/f'flags_{ds}_{mode}.json').write_text(json.dumps([dict(did=t['did'],tid=t['tid'],db=t['db'],**f) for t,f in zip(rows,flags)],indent=2))
        base=di_by_mode['baseline'];baseflags=flags_by_mode['baseline']
        for mode,dialogs in di_by_mode.items():
            if mode=='baseline':continue
            item=report['datasets'][ds][mode]
            paired={};bydb=defaultdict(lambda:dict(n_dialogues=0,dialogue_wins=0,dialogue_losses=0))
            for did in base:
                d=bydb[db_by_did[did]];d['n_dialogues']+=1
                d['dialogue_wins']+=dialogs[did]['ts'] and not base[did]['ts'];d['dialogue_losses']+=base[did]['ts'] and not dialogs[did]['ts']
            values=np.asarray([[d['dialogue_wins']-d['dialogue_losses'],d['n_dialogues']] for d in bydb.values()])
            rng=np.random.default_rng(345)
            picks=rng.integers(len(values),size=(10000,len(values)));sample=values[picks].sum(axis=1)
            item['im_database_bootstrap_95ci']=np.quantile(sample[:,0]/sample[:,1]*100,[.025,.975]).tolist()
            item['by_database_dialogues']=dict(bydb)
            for metric in ['em','ts','ex']:
                win=[did for did in base if dialogs[did][metric] and not base[did][metric]]
                loss=[did for did in base if base[did][metric] and not dialogs[did][metric]]
                n=len(win)+len(loss)
                two=min(1.,2*sum(math.comb(n,i) for i in range(min(len(win),len(loss))+1))/2**n) if n else 1.
                one=sum(math.comb(n,i) for i in range(len(win),n+1))/2**n if n else 1.
                paired[metric]=dict(winning_dialogues=win,losing_dialogues=loss,exact_two_sided_p=two,exact_one_sided_improvement_p=one)
            item['paired_dialogues']=paired
            gains=defaultdict(lambda:dict(wins=0,losses=0))
            for t,b,a in zip(rows,baseflags,flags_by_mode[mode]):
                k=str(min(int(t['tid']),4));gains[k]['wins']+=a['ts'] and not b['ts'];gains[k]['losses']+=b['ts'] and not a['ts']
            item['ts_turn_changes_by_depth']=dict(gains)
            print(ds,mode,'delta',item['delta'],'paired',paired['ts'],'db_ci',item['im_database_bootstrap_95ci'],flush=True)
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
