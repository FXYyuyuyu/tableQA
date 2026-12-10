"""Check causal timing and count the actual messages, including multiple senders."""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
folder = HERE/sys.argv[1]

def read(path):
    return json.loads(path.read_text())

def audit(ds):
    ids=read(folder/f'plan_{ds}.json')
    suffix='' if folder.name=='full' else f'_partial{len(ids)}'
    result=read(folder/f'report_{ds}{suffix}.json')
    rows=read(folder/f'rows_{ds}{suffix}.json')
    lookup={(r['did'],r['tid']):r for r in rows}
    hits=Counter()
    directions=Counter()
    types=Counter()
    pool=Counter()
    for did in ids:
        rollout=read(folder/'rollouts'/ds/f'{did}.json')
        exposed=False
        for tid,step in enumerate(rollout):
            r=lookup[did,tid]
            baseline=r['arms']['own']
            treated=r['arms']['peer']
            packets=[(k,src,f) for k,node in enumerate(step['peer'])
                     for src,f in zip(node['senders'],node['borrowed'])]
            if packets:
                assert tid
                hits['message_turns']+=1
                hits['message_followup_slots']+=len({p[0] for p in packets})
                hits['message_dialogues']+=not exposed
                if not exposed:
                    hits['first_exposure_when_baseline_correct']+=baseline['label']['ts']
                    hits['first_exposure_when_pool_missing']+=not any(baseline['ok'])
                    hits['first_exposure_when_pool_has_wrong_selection']+=not baseline['label']['ts'] and any(baseline['ok'])
            for k,src,f in packets:
                assert src!=step['peer'][k]['slot']
                previous = {n['slot']:n for n in rollout[tid-1]['peer']}
                assert f in previous[src]['records'] and f not in previous[step['peer'][k]['slot']]['records']
                directions[f"{src}→{step['peer'][k]['slot']}"]+=1
                types[f['kind']]+=1
            exposed |= bool(packets)
            if not exposed:
                assert [n['request'] for n in step['peer']]==[n['request'] for n in step['own']]
            for k in {p[0] for p in packets}:
                hits['receiver_sql_changed']+=treated['slots'][k]!=baseline['slots'][k]
                a,b=treated['ok'][k], baseline['ok'][k]
                hits['receiver_slot_gain']+=a and not b
                hits['receiver_slot_loss']+=b and not a
            if baseline['label']['ts']!=treated['label']['ts']:
                loser=baseline if treated['label']['ts'] else treated
                kind='win' if treated['label']['ts'] else 'loss'
                pool[kind+('_with_solution_already_in_other_arm' if any(loser['ok']) else '_with_coverage_change')]+=1
    return result,dict(hits=hits,directions=directions,types=types,flips=pool)

lines=['# 三链直接交换的在线配对结果','',
       '| 数据集 | 轨迹 | QM-TS | IM-TS | 候选覆盖 | 同错同簇对 |',
       '|---|---|---:|---:|---:|---:|']
details={}
for ds in ('sparc','cosql'):
    result,diagnosis=audit(ds)
    details[ds]={'routing':diagnosis,'scores':result['scores'],'paired':result['comparisons']['peer-own']}
    for arm,name in [('roles','私有轨迹'),('own','私有轨迹与自身结构化证据'),('peer','私有轨迹与直接交换')]:
        s=result['scores'][arm]
        lines.append(f"| {ds} | {name} | {s['qm_ts']}/{result['turns']} | {s['im_ts']}/{result['dialogues']} | {s['coverage']}/{result['turns']} | {s['wrong_pairs']} |")
(folder/'RESULTS.md').write_text('\n'.join(lines)+'\n')
(folder/'diagnostic.json').write_text(json.dumps(details,ensure_ascii=False,indent=2))
