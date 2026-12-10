"""State-specific vote discount and four-vote sensitivity on the e481 replay."""
import argparse
import pickle
import sys

from common482 import DATASETS, EXPS, HERE, execute
sys.path.insert(0,str(EXPS/'e481_trajectory_vote'))
import replay481 as original

base_frame=original.frame
base_choose=original.choose
ARMS = {
    'base': None,
    'placebo': (1,1,False,False),
    'failed_only': 'failed_only',
    'failed_raw': 'failed_raw',
    'four_vote': 'four_vote',
}


def frame(ds,row,submitted,mode,system):
    if mode in ('failed_only','failed_raw'):
        # Timeouts and unrecognized executions are abstentions. An empty result
        # is evidence only if the nonempty submitted result has four supporters.
        db=row['db']
        key='raw' if mode=='failed_raw' else 'sql'
        prev=[execute(ds,db,c[key]) for c in row['cands']]
        _,sig,_=execute(ds,db,submitted)
        support=sum(x[0]=='ok' and x[1]==sig for x in prev)
        bad={k for k,x in enumerate(prev) if x[0]=='error' or (x[0]=='empty' and support>=4)}
        return set(range(len(prev)))-bad,bad,True
    return base_frame(ds,row,submitted,(5,4,True,False) if mode=='four_vote' else mode,system)


def choose(row,default,mode,previous,system,proved):
    if mode in ('failed_only','failed_raw'):
        return base_choose(row,default,(2,1,False,False),previous,system,proved)
    if mode=='four_vote':
        return base_choose(row,default,(5,4,True,False),previous,system,proved,min_support=4)
    return base_choose(row,default,mode,previous,system,proved)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('ds',choices=DATASETS)
    args=parser.parse_args(original.ARGS)
    original.ARMS=ARMS
    original.frame=frame
    original.choose=choose
    original.HERE=HERE
    dest=HERE/f'report_{args.ds}.json'
    if dest.exists():
        raise FileExistsError(dest)
    original.evaluate(args.ds,original.frozen_system(),pickle.loads((original.ARCHIVE/'candidate_cache.pkl').read_bytes()))
    dest.replace(HERE/f'discount_{args.ds}.json')
