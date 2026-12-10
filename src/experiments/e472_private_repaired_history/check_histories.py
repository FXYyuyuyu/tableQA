"""Verify first-input control hashes and pair the suffix traces with their submitted outcomes."""
from collections import Counter
import json
from pathlib import Path
H=Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text())

def main(ds):
    tasks=read(H/f'exposures_{ds}.json')
    ids={t['did'] for t in tasks}
    with (H.parent/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open() as stream:
        archive={d['did']:d for d in map(json.loads,stream) if d['did'] in ids}
    scores={(r['did'],r['tid']):r for r in read(H/f'paired_{ds}.json')}
    summary=Counter()
    cases=[]
    for t in tasks:
        did,k=t['did'],t['slot']
        arms={a:read(H/'suffixes'/f'{ds}-{did}-{k}-{a}.json') for a in ('native','own')}
        for first,(a,b) in enumerate(zip(arms['native'],arms['own'])):
            tid=a['tid']
            assert b['tid']==tid
            old=archive[did]['turns'][tid]['arms']['independent']['chains'][k]
            if not first:
                assert a['history_sha256']==old['history_input_sha256']
                assert a['previous']!=b['previous']
                assert a['history_sha256']!=b['history_sha256']
                summary['first_control_hash_matches']+=1
            summary['native_history_matches_archive']+=a['history_sha256']==old['history_input_sha256']
            summary['native_predictions_match_archive']+=a['raw']==old['pred_sql']
            summary['different_effective_prompts']+=a['request']!=b['request']
            summary['different_raw_candidates']+=a['raw']!=b['raw']
            if a['request']==b['request'] and a['raw']!=b['raw']:
                # Some chain assemblers consult the SQL state after generation.
                summary['same_prompt_different_candidate']+=1
            r=scores[did,tid]
            new,control=r['flags']['own'][k],r['flags']['native'][k]
            if new!=control:
                cases.append(dict(did=did,tid=tid,slot=k+1,db=t['db'],question=r['q'],
                                  direction='win' if new else 'loss',selected={arm:r['labels'][arm]['ts'] for arm in ('native','own')}))
    return dict(counts=summary,cases=cases)

if __name__=='__main__':
    import sys
    ds=sys.argv[1]
    (H/f'audit_{ds}.json').write_text(json.dumps(main(ds),ensure_ascii=False))
