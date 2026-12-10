"""Run each policy through complete, causally ordered conversations."""
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace

from policy import ARMS, EXPS, HERE, ROOT, execute, note, operation, route
from prepare import archive

sys.path.insert(0, str(EXPS / 'e392_history_factorial'))
import generate_full as gen
from history import replace_sql
from mtsql.state.sql_state import extract

G = gen.G
LOCKS = [threading.Lock() for _ in range(251)]


def dump(path, record):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(record, ensure_ascii=False))
    temp.replace(path)


class SingleCall:
    def __init__(self, model, tok, cfg, hint, ds):
        self.ds = ds
        self.model, self.tok, self.cfg, self.hint = model, tok, cfg, hint
        self.key = None

    def chat(self, messages, max_tokens=4000, **kwargs):
        assert self.key is None, 'one model response per slot'
        if self.hint:
            messages = [*messages[:-1], dict(messages[-1], content=messages[-1]['content'] + '\n\n' + self.hint)]
        kwargs.setdefault('think', self.cfg.think)
        length = len(self.tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                  enable_thinking=kwargs['think']))
        budget = min(max_tokens, 16384 - length - 128)
        assert budget > 0
        self.key = G.request_key(messages, budget, dict(kwargs, endpoint=str(self.model.base_url)))
        path = HERE / 'requests' / self.ds / (self.key + '.json')
        with LOCKS[int(self.key[:6], 16) % len(LOCKS)]:
            if not path.exists():
                result = self.model.chat.completions.create(model='Qwen3-8B', messages=messages,
                    temperature=0, top_p=1, max_tokens=budget,
                    extra_body={'chat_template_kwargs': {'enable_thinking': kwargs['think']}})
                assert result.model == 'Qwen3-8B'
                choice = result.choices[0]
                text = choice.message.content or ' '
                dump(path, dict(text=text, usage=result.usage.model_dump(), finish=choice.finish_reason))
            return json.loads(path.read_text())['text']


def view(history, op, anchor):
    if op == 'm1':
        older = [replace(c, pred_sql='', carried_text='', sql_state={}) for c in history[:-1]]
        return older + [replace(history[-1], pred_sql=anchor, carried_text='SQL: ' + anchor,
                                sql_state=extract(anchor).to_dict())]
    if op == 'x':
        c = history[-1]
        try:
            carried = replace_sql(c.carried_text, anchor, c.pred_sql)
        except ValueError:
            # A budget-limited or malformed reply may have no terminal SQL field.
            carried = c.carried_text.rstrip() + '\nSQL: ' + anchor
        return history[:-1] + [replace(c, pred_sql=anchor, sql_state=extract(anchor).to_dict(),
                                        carried_text=carried)]
    return list(history)


def run(ds, all_dialogues):
    from openai import OpenAI
    panel = json.loads((HERE / 'panels.json').read_text())[ds]['ids']
    outdir = HERE / 'dialogs'
    outdir.mkdir(exist_ok=True)
    (HERE / 'requests' / ds).mkdir(parents=True, exist_ok=True)
    tok, cfgs, prompts, dialogs = gen.setup(ds)
    models = [OpenAI(base_url=f'http://127.0.0.1:{port}/v1', api_key='EMPTY', max_retries=0,
                     timeout=600) for port in (8017, 8018)]
    drops = {cfg.demo_drop for cfg in cfgs}
    assert len(drops) == 1 and all(c.history_mode == 'response' for c in cfgs)
    drop = drops.pop()
    G.TR._DROP = set(json.loads((ROOT / drop).read_text())) if drop else set()

    def dialogue(d):
        did, db = d['did'], d['db']
        dest = outdir / f'{ds}-{did}.json'
        if dest.exists():
            return
        dialog = dialogs[int(did)]
        assert db == dialog['database_id'] and len(dialog['interaction']) == len(d['turns'])
        histories = {a: [[] for _ in range(7)] for a in ARMS}
        output = []
        for tid, source in enumerate(d['turns']):
            native = source['arms']['independent']['chains']
            turn = {}
            for arm in ARMS:
                logs, group = [], histories[arm]
                sqls = [h[-1].pred_sql for h in group] if tid else []
                ev = [execute(ds, db, s) for s in sqls]
                actions = route(sqls, ev) if tid else {}
                for k, (cfg, history, old) in enumerate(zip(cfgs, group, native)):
                    assert old['question'] == dialog['interaction'][tid]['utterance']
                    act = actions.get(k)
                    op = operation(arm, act)
                    anchor = sqls[act['donor']] if op in ('x', 'm1') else None
                    state = G.DialogueState(dialog_id=did, db_id=db, commits=view(history, op, anchor))
                    hint = note(op, k, act, sqls, ev)
                    if op == 'm1':
                        hint = ('Previous user questions: ' + json.dumps([c.utterance for c in history]) +
                                '\nPrevious SQL anchor: ' + anchor)
                    client = SingleCall(models[(int(did) + k) % 2], tok, cfg, hint, ds)
                    G.TR._TLS.exclude_db = db if cfg.retrieval_exclude_same_db else None
                    G.TR._TLS.partition = tuple(map(int, cfg.retrieval_partition.split('/'))) if cfg.retrieval_partition else None
                    G.TR._TLS.excl = None
                    G._run_turn(cfg, client, prompts[k], state, int(did), dialog, tid)
                    assert client.key and len(state.commits) == tid + 1
                    commit = state.commits[-1]
                    key, origin = client.key, 'request'
                    history.append(commit)
                    logs.append(dict(sql=commit.pred_sql, op=op, action=act if op else None, request=key, origin=origin))
                turn[arm] = logs
            assert tid or all(turn[a] == turn['independent'] for a in ARMS)
            output.append(turn)
        dump(dest, dict(did=did, db=db, turns=output))
        print('DONE', ds, did, flush=True)

    with ThreadPoolExecutor(24) as pool:
        futures = [pool.submit(dialogue, d) for d in archive(ds) if all_dialogues or d['did'] in panel]
        for future in as_completed(futures):
            future.result()
    for model in models:
        model.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=('sparc', 'cosql'))
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    run(args.dataset, args.full)
