"""Keep six archived native chains and run P2 causally through each affected suffix."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from common480 import (ARMS, DATASETS, HERE, RECEIVER, ROOT, chains, controls_order,
                       read, snapshots, sqls, write)
from terminal479 import G, TurnCommit, native, summary
from waves import packet
from e477_components import projection


def profile(ds, db, sql):
    observed = packet(ds, db, sql)
    conditions = summary(ds, db, sql)
    shown = projection(ds, db, sql)
    if shown:
        conditions['projected_fields'] = list(shown)
    return dict(conditions=conditions, **{k: observed[k] for k in ('rows', 'columns', 'sample') if k in observed})


def compose(current, previous):
    blocks = []
    if current:
        blocks.extend([
            'Two independent interpretations of the latest question were observed on the source database. '
            'Neither has priority. Check exact requested fields, entity scope and filters against the user questions. '
            'Decide independently and keep your normal planning and SQL output format.',
            json.dumps(current, ensure_ascii=False),
        ])
    if previous:
        blocks.extend([
            'An independent consensus interpretation of the immediately preceding user question had the '
            'following conditions and source-database observations. They can be mistaken, and sample rows '
            'are partial. Preserve only the conditions and entity scope that the latest utterance '
            'continues. Explicit replacements and resets in the user questions take precedence.',
            json.dumps(previous, ensure_ascii=False),
        ])
    return '\n'.join(blocks)


def generate(ds, workers, limit, did_filter):
    from openai import OpenAI

    targets = read(HERE/f'plan_{ds}.json')['dialogues']
    if did_filter:
        targets = [d for d in targets if d['did'] in did_filter]
        assert len(targets) == len(did_filter)
    if limit:
        targets = targets[:limit]
    selected = {r['did']: r for r in targets}
    (HERE/'dialogs').mkdir(exist_ok=True)
    (HERE/'requests'/ds).mkdir(parents=True, exist_ok=True)
    native.HERE = HERE
    cfg = G.RunConfig.from_yaml(str(ROOT/f'src/runs/{native.gen.RUNS[ds][RECEIVER]}/config.yaml'))
    assert cfg.history_mode == 'response'
    G.TR._DROP = set(read(ROOT/cfg.demo_drop)) if cfg.demo_drop else set()
    prompter = G.make_prompter(cfg)
    tok = G.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b', local_files_only=True)
    models = [OpenAI(base_url=f'http://127.0.0.1:{p}/v1', api_key='EMPTY', max_retries=0, timeout=600)
              for p in (8017, 8018)]

    def work(d):
        did, db = d['did'], d['db']
        out = HERE/'dialogs'/f'{ds}-{did}.json'
        if out.is_file():
            return
        traces = [chains(t) for t in d['turns']]
        rows = list(map(sqls, traces))
        gates = {r['tid']: r for r in selected[did]['turns']}
        first = min(gates)
        dialog = dict(database_id=db, interaction=[dict(utterance=t[RECEIVER]['question'], query='') for t in traces])
        prefix = [TurnCommit(r['turn_id'], r['question'], r['pred_sql'], r['response'], r['sql_state'])
                  for r in (t[RECEIVER] for t in traces[:first])]
        histories = {a: list(prefix) for a in ARMS}
        outputs = []
        for tid in range(first, len(traces)):
            gate = gates.get(tid)
            current, previous = [], None
            if gate:
                selected_queries = [rows[tid][g[0]] for g in gate['groups']]
                if controls_order(ds, did, tid):
                    selected_queries.reverse()
                current = [profile(ds, db, s) for s in selected_queries]
                if gate['prior']:
                    previous = profile(ds, db, rows[tid-1][gate['prior'][0]])
            result = {}
            for arm in ARMS:
                hint = compose(current if arm != 'control' else None, previous if arm == 'previous' else None)
                state = G.DialogueState(dialog_id=did, db_id=db, commits=list(histories[arm]))
                client = native.SingleCall(models[(int(did)+RECEIVER)%2], tok, cfg, hint, ds)
                G.TR._TLS.exclude_db = db if cfg.retrieval_exclude_same_db else None
                G.TR._TLS.partition = tuple(map(int, cfg.retrieval_partition.split('/'))) if cfg.retrieval_partition else None
                G.TR._TLS.excl = None
                G._run_turn(cfg, client, prompter, state, int(did), dialog, tid)
                assert client.key and len(state.commits) == tid + 1
                histories[arm] = state.commits
                result[arm] = dict(sql=state.commits[-1].pred_sql, request=client.key)
            outputs.append(dict(tid=tid, gate=gate, arms=result))
        write(out, dict(did=did, db=db, turns=outputs))
        print('DONE', ds, did, len(outputs), flush=True)

    try:
        with ThreadPoolExecutor(workers) as pool:
            for _ in pool.map(work, (d for d in snapshots(ds) if d['did'] in selected)):
                pass
    finally:
        for model in models:
            model.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('ds', choices=DATASETS)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--limit', type=int)
    p.add_argument('--did', action='append')
    args = p.parse_args()
    generate(args.ds, args.workers, args.limit, args.did)
