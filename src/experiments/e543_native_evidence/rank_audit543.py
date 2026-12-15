"""Audit the one-card policy against candidate-aware evidence on frozen native pools."""
from collections import Counter, defaultdict
import json
import sys

from run543 import EXPS, HERE, read, write
from evidence543 import CARRY, RESET, current_packet, display_wording, has_binding, source_cards, user_text


def run(ds):
    plans = read(HERE / f'plan_{ds}.json')
    ids = set(plans['ids'])
    base = read(EXPS / 'e523_compact_roster' / f'rows_full_{ds}.json')
    grouped = defaultdict(list)
    for row in base:
        if row['did'] in ids:
            grouped[row['did']].append(row)
    result = Counter()
    examples = []
    with (EXPS / 'e392_history_factorial' / f'dialogs_{ds}.jsonl').open() as stream:
        for data in map(json.loads, stream):
            did, db = data['did'], data['db']
            if did not in ids:
                continue
            before = None
            before_q = ''
            first = next((row['tid'] for row in grouped[did] if not row['arms']['P167']['label']['ts']), None)
            for tid, turn in enumerate(data['turns']):
                items = turn['arms']['independent']['chains']
                q = user_text(items[5]['question'])
                own = items[5]['pred_sql']
                reference = grouped[did][tid]['arms']['P167']
                donors = [source_cards(ds, db, items[k]['pred_sql'], items[k]['question'], tid,
                                       f'P{k+1}', items[k]['response']) for k in (0,6)]
                vanilla = current_packet(donors)
                observed = [[c for c in d if not has_binding(ds, db, own, c)] for d in donors]
                targeted = current_packet(observed)
                is_failure = not reference['label']['ts'] and not reference['ok'][1]
                result.update(cards=int(bool(vanilla)), actionable=int(bool(targeted)),
                              actionable_failure=int(bool(targeted) and is_failure),
                              targeted_added=int(bool(targeted) and (vanilla is None
                                                or has_binding(ds, db, own, vanilla))),
                              before_first=int(bool(targeted) and first is not None and tid <= first),
                              targeted_new_cover=int(bool(targeted) and not any(reference['ok'])))
                change = display_wording(q)
                explicit = CARRY.search(q)
                if before is not None and (explicit or change and change[0] == 'add') and not RESET.search(q):
                    result['history_cue'] += 1
                    older = [c for d in before for c in d if
                             (c['kind'] == 'value' and explicit or
                              c['kind'] == 'display' and change and change[0] == 'add')]
                    candidate = current_packet([older])
                    result['history_source_card'] += candidate is not None
                    if candidate and not has_binding(ds,db,own,candidate):
                        result['history_missing_in_current_draft'] += 1
                if targeted and is_failure:
                    examples.append(dict(did=did, tid=tid, db=db, question=q, previous=before_q,
                                         native_selected=reference['chosen'], evidence=targeted, own=own))
                before, before_q = donors, q
    write(HERE / f'rank_audit_{ds}.json', dict(counts=result, examples=examples))
    print(ds, dict(result), flush=True)


if __name__ == '__main__':
    run(sys.argv[1])
