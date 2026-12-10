"""Make the optional intermediate query part of the system's own output grammar."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'e450_relation_compiler'
sys.path.insert(0, str(PREVIOUS))
import generate_native as native

SCHEMA = """Output the INTENT, TABLES, FILTERS, OPERATIONS and PROJECTION lines below. Then choose a format:
For a membership test against earlier entities or displayed values, or when filtering/ranking a grouped relation, first give INNER and OUTER on separate lines and finish with SQL. For an ordinary projection, filter or one-level grouping, give SQL directly.
INNER: one SELECT exposing named columns at the intended grain; preserve the original entity key if referring to entities, or expose the actual requested value when referring to values.
OUTER: one SELECT consuming __scope exactly once; use the named intermediate columns, preserving the intended multiplicity.
SQL: one complete standalone SQLite query, usable without the INNER/OUTER fields.
Write the labels literally. Each SQL expression occupies one line."""
STRICT = 'Output exactly these labelled lines and nothing else:'

class RelationClient(native.NativeClient):
    def chat(self, messages, max_tokens, think=False):
        if self.compile:
            messages = [dict(m) for m in messages]
            assert STRICT in messages[0]['content']
            messages[0]['content'] = messages[0]['content'].replace(STRICT, SCHEMA)
        return super().chat(messages, max_tokens, think)


def run(ds, dialog, cfg, prompter, tokenizer):
    destination = HERE / 'dialogs' / f"mirror-{ds}-{dialog['did']}.json"
    if destination.exists():
        return
    old = native.gen.read(PREVIOUS / 'dialogs' / destination.name)
    archived = ARCHIVE[dialog['did']]['turns']
    state = native.gen.DialogueState(dialog['did'], dialog['db'])
    database = native.gen.ROOT/'data'/ds/'database'/dialog['db']/(dialog['db']+'.sqlite')
    client = RelationClient(tokenizer, 8017+int(dialog['did'])%2, database)
    payload = dict(database_id=dialog['db'], interaction=[dict(utterance=q,query='') for q in dialog['qs']])
    activated = False
    output = []
    for j, (q, before) in enumerate(zip(dialog['qs'], old)):
        assert q == before['q'] and j == before['tid']
        active = bool(native.TRIGGER.search(q))
        activated |= active
        if not activated:
            previous = archived[j]['arms']['independent']['chains'][1]
            state.commit(j,q,previous['pred_sql'],previous['response'])
            treatment = dict(sql=previous['pred_sql'],reason='archived_prefix')
        else:
            state._fb_note = native.PLAN if active else ''
            client.compile = active
            client.reason, client.key, client.compiled_sql = 'standard', None, None
            trace = native.G._run_turn(cfg,client,prompter,state,int(dialog['did']),payload,j)
            assert client.key and trace['response'].strip()
            treatment = dict(sql=trace['pred_sql'],request=client.key,reason=client.reason,
                             compiled_sql=client.compiled_sql,active=active)
        output.append(dict(did=dialog['did'],tid=j,db=dialog['db'],q=q,arms=dict(
            native=before['arms']['native'],text=before['arms']['text'],compiled=treatment)))
    assert len(output) == len(dialog['qs'])
    native.gen.write(destination,output)


if __name__ == '__main__':
    native.HERE = native.stream_transport.H = HERE
    for name in ('dialogs','requests'):
        (HERE/name).mkdir(exist_ok=True)
    tokenizer=native.gen.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    for ds in native.gen.RUNS:
        panel=native.gen.read(PREVIOUS/f'panel_mirror_{ds}.json')
        native.gen.write(HERE/f'panel_mirror_{ds}.json',panel)
        ARCHIVE={d['did']:d for d in map(json.loads,(HERE.parent/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open())}
        cfg=native.gen.RunConfig.from_yaml(str(native.gen.ROOT/'src/runs'/('e318t_plan1' if ds=='sparc' else 'e326t_plan1')/'config.yaml'))
        prompter=native.gen.make_prompter(cfg)
        with ThreadPoolExecutor(18) as ex:
            list(ex.map(lambda d:run(ds,d,cfg,prompter,tokenizer),panel))
        print(ds,len(panel),flush=True)
