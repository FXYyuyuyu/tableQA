#!/usr/bin/env python3
"""Freeze inference features for ALL train candidates, then reveal labels for audit."""
import hashlib
import json
import pickle
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from canonical import canonicalize, evidence

H = Path(__file__).resolve().parent
R = H.parents[2]


def write(name, value):
    (H/name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def main():
    write('status.json', dict(state='extracting_all_inference_features'))
    schemas = {}
    for ds in ('sparc', 'cosql'):
        for t in json.loads((R/f'data/{ds}/tables.json').read_text()):
            tabs, cols = t['table_names_original'], t['column_names_original']
            fields = {tab.lower(): set() for tab in tabs}
            for ti, col in cols:
                if ti >= 0:
                    fields[tabs[ti].lower()].add(col.lower())
            fks = []
            for child, parent in t['foreign_keys']:
                a,c = cols[child];b,p = cols[parent]
                fks.append((tabs[a].lower(),c.lower(),tabs[b].lower(),p.lower()))
            schemas[t['db_id']] = (fields, fks)
    @lru_cache(maxsize=None)
    def features(sql, db):
        return canonicalize(sql, *schemas[db])
    changes = {}
    for line in (R/'src/experiments/e357_contract_select/events.jsonl').read_text().splitlines():
        c = json.loads(line)
        changes[(c['dataset'],str(c['did']),int(c['tid']))] = c['after']
    data, annotations, winners = {}, {}, {}
    path = H/'inference_evidence.jsonl'
    with path.open('w') as out:
        for ds in ('sparc','cosql'):
            a = pickle.loads((R/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl').read_bytes())
            data[ds] = a
            context = defaultdict(list)
            records, win = [], []
            for i,t in enumerate(a['turns']):
                did = str(t['did'])
                candidates = []
                for k,sql in enumerate(t['sqls']):
                    f = features(sql,t['db']);ev = evidence(f,t['q'],context[did])
                    candidates.append(dict(dataset=ds,index=i,did=did,tid=int(t['tid']),db=t['db'],slot=k,sql=sql,features=f,evidence=ev))
                current_values = {v['value'] for c in candidates for cond in c['evidence']['conditions'] for v in cond['literal_sources'] if v['current']}
                for c in candidates:
                    own = {v['value'] for cond in c['evidence']['conditions'] for v in cond['literal_sources'] if v['current']}
                    c['evidence']['flags']['current_value_used_elsewhere_missing'] = bool(current_values-own)
                    out.write(json.dumps(c,ensure_ascii=False)+'\n')
                records.append(candidates)
                current = changes.get((ds,did,int(t['tid'])),t['win'])
                wf = features(current,t['db']);we = evidence(wf,t['q'],context[did])
                used = {v['value'] for c in we['conditions'] for v in c['literal_sources'] if v['current']}
                we['flags']['current_value_used_elsewhere_missing'] = bool(current_values-used)
                win.append(dict(sql=current,features=wf,evidence=we))
                context[did].append(t['q'])
            annotations[ds],winners[ds] = records,win
            print('FEATURES_FROZEN',ds,len(records),sum(map(len,records)),flush=True)
    freeze = dict(inference_records_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  source_sha256={n:hashlib.sha256((H/n).read_bytes()).hexdigest() for n in ('canonical.py','census.py','PREREG.md')},
                  labels_or_gold_in_inference_file=False)
    write('feature_freeze.json',freeze)
    write('status.json',dict(state='scoring_frozen_measurements'))
    results, headroom = {}, []
    for ds,a in data.items():
        populations = defaultdict(list)
        representation_reasons = Counter()
        diff = Counter();head_n=0;original_n=0
        for i,t in enumerate(a['turns']):
            for k,c in enumerate(annotations[ds][i]):
                ok=bool(a['OK'][i][k]);eligible=a['SG'][i][k] is not None
                populations['all_candidates'].append((c,ok))
                if eligible:populations['executable_candidates'].append((c,ok))
                representation_reasons.update(c['features']['reasons'])
            win = winners[ds][i]
            matching = [k for k,s in enumerate(t['sqls']) if s==win['sql']]
            if matching:
                assert len({bool(a['OK'][i][k]) for k in matching})==1
                ok = bool(a['OK'][i][matching[0]])
            else:
                assert win['sql']==t['win'], (ds,i)
                ok = bool(a['WOK'][i])
            populations['current_winners'].append((win,ok))
            populations['current_correct_winners' if ok else 'current_wrong_winners'].append((win,ok))
            if a['WOK'][i]:continue
            correct=[k for k in range(7) if a['OK'][i][k] and a['SG'][i][k]==a['w_sig'][i]]
            if not correct:continue
            original_n+=1
            if ok:continue
            head_n+=1
            pairs=[]
            for k in correct:
                f,g=win['features'],annotations[ds][i][k]['features']
                if not(f['safe'] and g['safe']):
                    pairs.append(dict(slot=k,comparable=False,reasons=sorted(set(f['reasons']+g['reasons']))));continue
                keys=('tables','inner_fk_edges','conditions','projection','group','having','order','limit','offset','distinct','non_inner_joins')
                # Root fields are compared at the root. Extra nested SELECTs must
                # not inflate every field difference merely by changing list size.
                delta=[key for key in keys if f['scopes'][0][key]!=g['scopes'][0][key]]
                if f['root_type']!=g['root_type']:delta.append('root_type')
                if len(f['scopes'])!=len(g['scopes']):delta.append('scope_count')
                if f['scopes'][1:]!=g['scopes'][1:]:delta.append('nested_scopes_differ')
                same=f['fingerprint']==g['fingerprint']
                pairs.append(dict(slot=k,comparable=True,differences=delta,same_canonical_fingerprint=same))
            for key in set(k for p in pairs if p['comparable'] for k in p['differences']):diff[key]+=1
            diff['at_least_one_comparable_alternative']+=any(p['comparable'] for p in pairs)
            diff['at_least_one_canonically_equal_alternative']+=any(p.get('same_canonical_fingerprint') for p in pairs)
            headroom.append(dict(dataset=ds,index=i,did=str(t['did']),tid=t['tid'],db=t['db'],q=t['q'],
                selected_sql=win['sql'],selected_features=win['features'],selected_evidence=win['evidence'],
                correct_original_cluster_alternatives_evaluation_only=[dict(sql=t['sqls'][k],slot=k,features=annotations[ds][i][k]['features'],evidence=annotations[ds][i][k]['evidence']) for k in correct],pair_differences=pairs))
        summary={}
        for name,items in populations.items():
            flags=sorted({k for c,_ in items for k in c['evidence']['flags']})
            summary[name]=dict(n=len(items),correct=sum(ok for _,ok in items),incorrect=sum(not ok for _,ok in items),
                flags={f:dict(flagged=sum(c['evidence']['flags'][f] for c,_ in items),
                    flagged_correct=sum(c['evidence']['flags'][f] and ok for c,ok in items),
                    flagged_incorrect=sum(c['evidence']['flags'][f] and not ok for c,ok in items)) for f in flags})
        assert summary['all_candidates']['n']==(8631 if ds=='sparc' else 14406)
        assert original_n==(37 if ds=='sparc' else 57)
        results[ds]=dict(populations=summary,canonical_unsupported_reason_counts=dict(representation_reasons),
            original_same_cluster_headroom=original_n,remaining_after_e358=head_n,
            remaining_headroom_normalized_differences=dict(diff))
    write('summary.json',dict(scope='Full frozen train measurement, not a filter or strategy',feature_freeze=freeze,datasets=results))
    (H/'remaining_headroom_evaluation_only.jsonl').write_text(''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in headroom))
    write('status.json',dict(state='complete',datasets={ds:dict(all_candidates=d['populations']['all_candidates']['n'],current_winners=d['populations']['current_winners']['n'],remaining_original_same_cluster=d['remaining_after_e358']) for ds,d in results.items()}))
    print(json.dumps(results,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        write('status.json',dict(state='failed',error=repr(exc)));raise
