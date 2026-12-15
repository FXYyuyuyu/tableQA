"""Three native complete solvers with single-card natural-turn ablations."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
for name in ('e477_seven_call_evidence', 'e541_disagreement_witness', 'e537_peer_edit_ceiling',
             'e482_niche_mutation'):
    sys.path.insert(0, str(EXPS / name))
from empty482 import G, configure, native, setup_slots
from openai import OpenAI
from evidence543 import control_card, current_packet, historical_packet, render_card, source_cards

SLOTS = (0, 5, 6)
ARMS = ('native', 'current_text', 'current_peer', 'history_own', 'history_peer')
INSTRUCTION = ('Check this optional observation against the visible conversation and schema. '
               'It can be irrelevant to the requested answer. Use only the specific supported '
               'binding or operation. Independently solve the complete request, retain your '
               'normal operation mapping and output format.')


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1))
    tmp.replace(path)


def data_without_labels(ds):
    data = {}
    path = EXPS / 'e383_baseline_interface' / f'pool_{ds}_scoped_values.json'
    for row in read(path):
        rows = data.setdefault(row['did'], [])
        assert len(rows) == row['tid']
        rows.append((row['db'], row['q']))
    return data


def freeze(ds):
    data = data_without_labels(ds)
    used = {data[did][0][0] for did in read(EXPS / 'e542_trispace' / f'plan_{ds}.json')}
    for basename in ('e539_factorial_state', 'e539_factorial_state/enriched'):
        used.update(data[did][0][0] for did in read(EXPS / basename / f'plan_{ds}.json'))
    used.update(x['db'] for x in read(EXPS / 'e540_history_branch' / f'frozen_{ds}.json')['pilot'].values())
    rank = lambda d: hashlib.sha256(f'543/native-evidence/v1/{ds}/{d}'.encode()).digest()
    eligible = [d for d in data if data[d][0][0] not in used and len(data[d]) >= 2]
    draw = sorted(eligible, key=rank)
    chosen = draw[:64]
    assert len(chosen) == 64
    result = dict(ids=chosen, reserve=draw[64:], excluded_dbs=sorted(used),
                  turns=sum(len(data[d]) for d in chosen))
    path = HERE / f'plan_{ds}.json'
    if path.exists():
        assert read(path) == result
    else:
        write(path, result)


def as_hint(packet):
    return INSTRUCTION + '\n' + json.dumps(packet, ensure_ascii=False) if packet else ''


def run(ds):
    data = data_without_labels(ds)
    plan = read(HERE / f'plan_{ds}.json')
    ids = plan['ids']
    out = HERE / 'rollouts' / ds
    out.mkdir(parents=True, exist_ok=True)
    (HERE / 'requests' / ds).mkdir(parents=True, exist_ok=True)
    native.HERE = HERE
    tokenizer, configs, prompts = setup_slots(ds, SLOTS)
    models = [OpenAI(base_url=f'http://127.0.0.1:{port}/v1', api_key='EMPTY',
                     timeout=360, max_retries=1) for port in (8017, 8018)]

    def dialogue(did):
        path = out / f'{did}.json'
        if path.exists():
            assert len(read(path)) == len(data[did])
            return did
        db = data[did][0][0]
        questions = [q for _, q in data[did]]
        conv = dict(database_id=db, interaction=[dict(utterance=q, query='') for q in questions])
        slots = {k: G.DialogueState(dialog_id=did, db_id=db) for k in (0, 6)}
        states = {a: G.DialogueState(dialog_id=did, db_id=db) for a in ARMS}
        rollout = []

        def generate(slot, state, role, turn, packet=None):
            cfg = configs[slot]
            configure(cfg, db)
            client = native.SingleCall(models[(int(did) + slot) % 2], tokenizer, cfg,
                                       as_hint(packet), ds)
            trace = G._run_turn(cfg, client, prompts[slot], state, int(did), conv, turn)
            assert client.key and len(state.commits) == turn + 1
            sql = trace['pred_sql'] or ''
            response = trace['response'] or ''
            usage = read(HERE / 'requests' / ds / f'{client.key}.json')['usage']
            return dict(sql=sql, request=client.key, usage=usage,
                        cards=source_cards(ds, db, sql, questions[turn], turn, role, response))

        for turn, question in enumerate(questions):
            previous = rollout[-1] if turn else None
            donors = [generate(k, slots[k], f'P{k+1}', turn) for k in (0, 6)]
            past_native = previous['P6']['history_own']['cards'] if previous else []
            now = current_packet([d['cards'] for d in donors])
            past = historical_packet(question, past_native, [d['cards'] for d in previous['donors']],
                                     [d['cards'] for d in donors]) if previous else None
            packets = dict(native=None,
                           current_text=control_card(ds, db, now, []) if now else None,
                           current_peer=render_card(now) if now else None,
                           history_own=control_card(ds, db, past, past_native) if past else None,
                           history_peer=render_card(past) if past else None)
            receivers = {a: generate(5, state, 'P6', turn, packets[a]) for a, state in states.items()}
            rollout.append(dict(db=db, question=question, donors=donors, P6=receivers,
                                candidates=dict(current=now, history=past), packets=packets))
        write(path, rollout)
        return did

    try:
        with ThreadPoolExecutor(int(os.environ.get('WORKERS', '22'))) as pool:
            jobs = [pool.submit(dialogue, did) for did in ids]
            for i, task in enumerate(as_completed(jobs), 1):
                print(ds, task.result(), i, len(ids), flush=True)
    finally:
        for model in models:
            model.close()


if __name__ == '__main__':
    operation, dataset = sys.argv[1:]
    {'freeze': freeze, 'run': run}[operation](dataset)
