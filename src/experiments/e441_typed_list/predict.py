"""Run typed-list generation on one user utterance per line; source turns are one-based."""
import argparse
import json
import sys

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True,choices=['sparc','cosql'])
    p.add_argument('--db',required=True)
    p.add_argument('--generator',choices=['plain','p3'],default='plain')
    args=p.parse_args()
    from typed_state import update
    from infer import predict
    for r in predict(args.dataset,args.db,sys.stdin,args.generator,transform=update):
        print(json.dumps(r,ensure_ascii=False),flush=True)
