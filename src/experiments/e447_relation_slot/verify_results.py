"""Recount the paired changes and match every scored replacement to the frozen seven-slot pool."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
sys.path.insert(0, str(EXPS / 'e441_typed_list'))
from verify import counts, read

NAMES = {p.name[:4]: p for p in EXPS.iterdir() if p.is_dir() and p.name[:4] in
         ('e447', 'e448', 'e449', 'e450', 'e451', 'e452', 'e453', 'e454', 'e455', 'e456')}


def identities(rows):
    keys = [(r['did'], r['tid']) for r in rows]
    assert len(keys) == len(set(keys))
    groups = defaultdict(list)
    for did, tid in keys:
        groups[did].append(tid)
    assert all(tids == list(range(len(tids))) for tids in groups.values())
    return keys


def verify():
    n = Counter()
    initial_dbs = {d['db'] for ds in ('sparc','cosql') for d in read(HERE/f'panel_mirror_{ds}.json')}
    for ds in ('sparc','cosql'):
        old = read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
        frozen = {(r['did'],r['tid']):r['sql'] for r in old}
        labels = read(NAMES['e448']/f'calibration_{ds}.json')
        candidates = {(r['did'], r['tid']):r for r in labels}
        for exp in ('e447','e450','e453','e454'):
            folder = NAMES[exp]
            summary = read(folder/'report.json')[ds]
            panel = read(folder/f'panel_mirror_{ds}.json')
            rows = read(folder/f'paired_{ds}.json')
            keys = identities(rows)
            assert len(keys) == summary['turns'] == sum(len(d['qs']) for d in panel)
            if exp in ('e450','e454'):
                assert not initial_dbs & {d['db'] for d in panel}
                assert len({d['db'] for d in panel}) == len(panel) == 24
            if exp == 'e453':
                assert panel == read(HERE/f'panel_mirror_{ds}.json')
            if exp == 'e454':
                assert panel == read(NAMES['e450']/f'panel_mirror_{ds}.json')
                before = read(NAMES['e450']/f'paired_{ds}.json')
                assert all(row['arms'][arm] == prev['arms'][arm] for row,prev in zip(rows,before) for arm in ('native','text'))
            for key,row in zip(keys,rows):
                assert row['arms']['archive']['sql'] == frozen[key]
                assert row['flags']['archive'] == candidates[key]['flags']
                assert row['labels']['archive'] == candidates[key]['base']
                for arm,ans in row['arms'].items():
                    assert all(ans['candidates'][k] == candidates[key]['sqls'][k] for k in (0,2,3,4,5,6))
                if exp in ('e450','e454'):
                    assert row['arms']['native'] == row['arms']['archive']
            if exp == 'e453':
                first = read(HERE/f'paired_{ds}.json')
                for view in ('ddl','compact'):
                    original='relation_'+view
                    amended=original+'_values'
                    detail=summary[amended+'_vs_no_values']
                    for measure,field in [('system','labels'),('slot','slot_labels')]:
                        paired=[dict(r,labels={amended:r[field][amended],original:o[field][original]}) for r,o in zip(rows,first)]
                        assert counts(paired,amended,original)==detail[measure]['counts']
                        n['paired_contrasts'] += 1
            for arm,info in summary['arms'].items():
                assert counts(rows,arm,'archive') == info['final']['counts']
                assert info['candidates']['covered'] == sum(any(r['flags'][arm]) for r in rows)
                n['paired_contrasts'] += 1
            for name,info in summary.get('contrasts',{}).items():
                arm,base = name.split('-')
                assert counts(rows,arm,base) == info['counts']
                n['paired_contrasts'] += 1
        for exp in ('e448','e451'):
            rows = read(NAMES[exp]/f'paired_{ds}.json')
            assert len(identities(rows)) == len(old)
            assert all(r['labels']['base'] == candidates[r['did'],r['tid']]['base'] for r in rows)
            report = read(NAMES[exp]/'report.json')[ds]
            for name,info in (report.items() if exp=='e448' else [('dispute', report)]):
                arm,base = name.split('-') if '-' in name else (name,'base')
                assert counts(rows,arm,base) == info['counts']
                n['paired_contrasts'] += 1
        for exp in ('e449','e452'):
            folder = NAMES[exp]
            if exp == 'e449':
                rep = read(folder/'report.json')[ds]
                for name in ('typo','group','combined'):
                    rows = read(folder/name/f'paired_{ds}.json')
                    assert counts(rows,'pool','base') == rep[name]['pair']['counts']
                    n['paired_contrasts'] += 1
                folder = folder/'broad_group'
            info = read(folder/'report.json')[ds]
            assert not any(info['final']['counts'].values())
        for folder,scored in [(NAMES['e449']/'broad_group','final'),(NAMES['e452'],'final'),(NAMES['e455'],'all')]:
            results = read(folder/'report.json')[ds]
            pool = read(folder/f'pool_train_{ds}.json')
            assert identities(pool)==identities(old)
            events={(r['did'],r['tid']):r for r in results['events']}
            paired=[]
            for row in pool:
                key=row['did'],row['tid']
                assert row['arms']['base']['sql']==frozen[key]
                baseline=candidates[key]['base']['ts']
                amend=row['arms']['pool']['sql']
                if amend==frozen[key]:
                    changed=baseline
                else:
                    assert key in events
                    changes=row['candidate_sql']['pool']
                    options={v for s,v in zip(changes,events[key]['flags']['pool']) if s==amend}
                    assert len(options)==1
                    changed=options.pop()
                paired.append(dict(did=row['did'],tid=row['tid'],db=row['db'],labels={'base':{'ts':baseline},'pool':{'ts':changed}}))
            assert counts(paired,'pool','base')==results[scored]['counts']
            n['paired_contrasts'] += 1
            if scored=='all':
                assert counts([r for r in paired if r['db']!='loan_1'],'pool','base')==results['outside_loan']['counts']
                n['paired_contrasts'] += 1
        grouped=read(NAMES['e456']/f'paired_{ds}.json')
        group_result=read(NAMES['e456']/'report.json')[ds]
        assert identities(grouped)==identities(old)
        assert counts(grouped,'group','base')==group_result['all']['counts']
        assert counts([r for r in grouped if r['db']!='insurance_fnol'],'group','base')==group_result['outside']['counts']
        n['paired_contrasts'] += 2
        newpool=read(NAMES['e456']/f'paired_e454_{ds}.json')
        assert identities(newpool)==identities(read(NAMES['e454']/f'paired_{ds}.json'))
        combined=read(NAMES['e456']/'e454_replay.json')[ds]
        for suffix,base_arm in [('compiled','control'),('native','native')]:
            assert counts(newpool,'adjusted',base_arm)==combined['versus_'+suffix]['counts']
            assert counts([r for r in newpool if r['db']!='insurance_fnol'],'adjusted',base_arm)==combined['outside_versus_'+suffix]['counts']
            n['paired_contrasts'] += 2
        n['frozen_candidate_labels'] += 7*len(labels)
    n['initial_relation_unique_requests'] = len(list((HERE/'requests').glob('*.json')))
    n['added_examples_unique_requests'] = len(list((NAMES['e453']/'requests').glob('*.json')))
    n['native_interface_unique_requests'] = len(list((NAMES['e450']/'requests').glob('*.json')))
    n['revised_interface_unique_requests'] = len(list((NAMES['e454']/'requests').glob('*.json')))
    return dict(n)


if __name__ == '__main__':
    result = verify()
    (HERE/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
