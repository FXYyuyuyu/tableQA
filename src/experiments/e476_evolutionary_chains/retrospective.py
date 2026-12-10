"""Where would the fixed policy have fired along independent archived dev histories?"""
import json
from collections import Counter, defaultdict
from policy import EXPS, HERE, execute, route


def census(ds):
    base = EXPS / 'e396_dev_history'
    paired = json.loads((EXPS / 'e429_final_system' / f'paired_{ds}.json').read_text())
    by_id = defaultdict(list)
    for row in paired:
        by_id[row['did']].append(row)
    stats = defaultdict(Counter)
    for did, rows in by_id.items():
        d = json.loads((base / ds / (did + '.json')).read_text())
        assert len(rows) == len(d['turns'])
        for prev, row in zip(d['turns'], rows[1:]):
            i, s = (row['arms'][a] for a in ('independent', 'shared'))
            raw = [c['pred_sql'] for c in prev['arms']['independent']['chains']]
            evidence = [execute(ds, d['db'], sql) for sql in raw]
            actions = route(raw, evidence)
            roles = {a['role'] for a in actions.values()}
            bucket = '+'.join(sorted(roles)) or 'none'
            previous_flags = rows[prev['tid']]['arms']['independent']['slots']
            for k, action in actions.items():
                n = stats['slot_' + action['role']]
                n['slots'] += 1
                n['previous_slot_correct'] += previous_flags[k]
                n['next_same_slot_correct'] += i['slots'][k]
                n['next_sole_correct'] += i['slots'][k] and sum(i['slots']) == 1
                if action['role'] == 'receive':
                    donor_correct = previous_flags[action['donor']]
                    n['donor_only_correct'] += donor_correct and not previous_flags[k]
                    n['receiver_only_correct'] += previous_flags[k] and not donor_correct
            for key in ('all', bucket):
                n = stats[key]
                n['followups'] += 1
                n['shared_win'] += s['final']['ts'] > i['final']['ts']
                n['shared_loss'] += s['final']['ts'] < i['final']['ts']
                if i['final']['ts'] and not s['final']['ts']:
                    n['shared_loss_still_covered'] += any(s['slots'])
                    n['shared_loss_became_uncovered'] += any(i['slots']) and not any(s['slots'])
                if s['final']['ts'] and not i['final']['ts']:
                    n['shared_win_new_coverage'] += any(s['slots']) and not any(i['slots'])
                n['coverage_gain'] += any(s['slots']) > any(i['slots'])
                n['coverage_loss'] += any(s['slots']) < any(i['slots'])
                n['independent_all_wrong'] += not any(i['slots'])
                n['single_miss_full_system_uncovered'] += (
                    sum(not t['arms']['full']['final']['ts'] for t in rows) == 1 and
                    not row['arms']['full']['final']['ts'] and not any(row['arms']['full']['slots']))
    return stats


if __name__ == '__main__':
    (HERE / 'dev_exposure.json').write_text(json.dumps({d: census(d) for d in ('sparc','cosql')}, indent=2))
