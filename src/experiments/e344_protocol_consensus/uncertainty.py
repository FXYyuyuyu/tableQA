#!/usr/bin/env python3
"""Dialogue- and database-paired IM uncertainty, evaluation-only."""
import json
import pickle
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def main():
    report=json.loads((HERE/'report.json').read_text())
    cases=list(map(json.loads,(HERE/'cases.jsonl').read_text().splitlines()))
    for ds in ('sparc','cosql'):
        a=pickle.load(open(ROOT/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl','rb'))
        changed={(str(c['did']),int(c['tid'])):c for c in cases if c['dataset']==ds}
        bd=defaultdict(list);ad=defaultdict(list);dbs={}
        for i,t in enumerate(a['turns']):
            did=str(t['did']);c=changed.get((did,int(t['tid'])))
            bd[did].append(bool(a['WOK'][i]));ad[did].append(bool(c['after_ok']) if c else bool(a['WOK'][i]));dbs[did]=t['db']
        dids=sorted(bd);diffs=np.asarray([int(all(ad[d]))-int(all(bd[d])) for d in dids])
        rng=np.random.default_rng(344)
        boot=diffs[rng.integers(len(diffs),size=(10000,len(diffs)))].mean(axis=1)*100
        agg=defaultdict(lambda:[0,0])
        for d,v in zip(dids,diffs):agg[dbs[d]][0]+=v;agg[dbs[d]][1]+=1
        vals=np.asarray(list(agg.values()));pick=rng.integers(len(vals),size=(10000,len(vals)))
        sample=vals[pick].sum(axis=1);dbboot=sample[:,0]/sample[:,1]*100
        report['datasets'][ds]['im_dialogue_bootstrap_95ci']=np.quantile(boot,[.025,.975]).tolist()
        report['datasets'][ds]['im_database_bootstrap_95ci']=np.quantile(dbboot,[.025,.975]).tolist()
        print(ds,report['datasets'][ds]['im_dialogue_bootstrap_95ci'],report['datasets'][ds]['im_database_bootstrap_95ci'])
    (HERE/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
