"""Run the e422 legacy parser through private dialogue histories at each scale."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
import fcntl
import hashlib
import json
import os
import pickle
from pathlib import Path
import sys
import threading

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
ROOT = HERE.parents[2]
OLD = EXPS / 'e396_dev_history'
sys.path[:0] = [str(OLD), str(EXPS / 'e363_parser_integrity')]
import generate_scale as old_scale
import legacy_parser
from mtsql.state.dialogue import DialogueState

G = old_scale.gen.G
TLS = threading.local()
EXPECTED = {'sparc': (422, 1203), 'cosql': (293, 1007)}


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha(value):
    return sha_bytes(value.encode())


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False))
    tmp.replace(path)


def parser(response, db_file):
    # Keep the frozen parser's normalization and validation logic.
    if getattr(TLS, 'parsing', None) is not None:
        TLS.parsing.append(response)
    return legacy_parser.structured_postprocess(response, db_file)


original_is_valid = legacy_parser._is_valid
verified_wta = set()


@lru_cache(maxsize=32768)
def legacy_is_valid(sql, db_file):
    if (db_file, sql) in verified_wta:
        return True
    return original_is_valid(sql, db_file)


legacy_parser._is_valid = legacy_is_valid


def restore_expensive_wta_observations():
    from mtsql.common import db_path
    from mtsql.execution import executor

    original = db_path('sparc', 'wta_1')
    suite = db_path('sparc', 'wta_1', testsuite=True)
    assert sha_bytes(Path(original).read_bytes()) == sha_bytes(Path(suite).read_bytes())
    stored = pickle.loads((OLD / 'scale/work_cache.pkl').read_bytes())
    archived = read(OLD / 'q14b/sparc/205.json')
    for turn in archived['turns'][1:]:
        r = turn['arms']['independent']['chains'][2]
        sql = r['pred_sql']
        result = r['exec']
        evidence = stored['execute', (sql, 'wta_1')]
        assert not evidence['error'] and evidence['value']['n'] == result['n_rows']
        assert result['status'] == 'ok' and 'ranking_points' in sql
        observed = evidence['value']['sig'][0]
        verified_wta.update({(original, sql), (suite, sql)})
        executor._cache[original, sql] = executor.ExecResult(
            columns=result['columns'], rows=observed, n_rows=result['n_rows'])



class ChangedRequest(Exception):
    pass


class Client(old_scale.gen.Client):
    def __init__(self, llm, tokenizer, did, cfg, online):
        super().__init__(llm, tokenizer, did, {}, {})
        self.cfg_think = cfg.think
        self.valid_seed = {}
        self.online = online
        self.archive = None
        self.force_fresh = False

    def chat(self, messages, max_tokens=4000, **kwargs):
        kwargs.setdefault('think', self.cfg_think)
        tokens = len(self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=kwargs['think']))
        budget = min(max_tokens, 16384 - tokens - 128)
        key = G.request_key(messages, budget, kwargs)
        if not self.force_fresh and self.archive is not None:
            record = self.archive['requests'][0]
            if record['prompt_sha256'] == key:
                self.last.append(dict(record, reused_archive=True))
                return self.archive['response']
        if not self.online:
            raise ChangedRequest(key)
        self.force_fresh = True
        return super().chat(messages, max_tokens, **kwargs)


def archived_raw_signatures(directory, ds):
    index = defaultdict(set)
    with (directory / 'stream_requests.jsonl').open() as stream:
        for line in stream:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r['state'] == 'complete' and r['key'].startswith(ds + ':'):
                index[r['key']].add(r['response_sha256'])
    return index


def main(size, ds, online):
    model = 'Qwen3-' + size + 'B'
    archive = OLD if size == '8' else OLD / ('q' + size + 'b')
    dest = HERE / ('q' + size + 'b') / ds
    dest.mkdir(parents=True, exist_ok=True)
    old_scale.stream_transport.H = dest
    os.environ['MTSQL_VALUE_SNAP_POLICY'] = 'legacy'
    G._run_turn.__globals__['structured_postprocess'] = parser

    audit = read(EXPS / 'e394_budget_audit' / 'audit_report.json')
    paths = [ROOT / 'src/runs' / r['run'] / 'config.yaml' for r in audit['datasets'][ds]['runs'][:7]]
    model_path = Path('/data/fxy/models/qwen3-' + size + 'b')
    invariants = [*paths, Path(old_scale.gen.__file__), Path(old_scale.gen.M.__file__),
                  Path(old_scale.__file__), model_path/'config.json', model_path/'tokenizer_config.json']
    hashes = {str(p): sha_bytes(p.read_bytes()) for p in invariants}
    if size == '8':
        old_manifest = read(archive / f'manifest_{ds}.json')
        assert all(old_manifest[str(p.relative_to(ROOT))] == hashes[str(p)] for p in paths)
    else:
        recorded = read(archive / f'manifest_{ds}.json')
        assert recorded['model'] == model
        assert recorded['files'] == hashes
    manifest = dict(model=model, dataset=ds, split='dev', parser='e363 legacy', value_snap='legacy',
                    history='private', configs=hashes,
                    parser_hash=sha_bytes(Path(legacy_parser.__file__).read_bytes()))
    mf = dest.parent / f'manifest_{ds}.json'
    if mf.exists():
        assert read(mf) == manifest
    else:
        write(mf, manifest)

    configs = [G.RunConfig.from_yaml(str(p)) for p in paths]
    for cfg in configs:
        assert cfg.model == 'Qwen3-8B' and cfg.dataset == ds and not cfg.dialog_ids
        assert cfg.history_mode == 'response' and cfg.value_snap and cfg.prompt_mode == 'structured'
        assert cfg.gen_mode in ('', 'edit', 'chainrw', 'plan2', 'opfirst')
        assert cfg.gen_mode != 'plan2' or cfg.plan_single_call
        assert not any(getattr(cfg, k, None) for k in (
            'component_edit', 'slot_value', 'online_repair', 'exec_check',
            'first_skel_twostage', 'lesson_intent_follow', 'prev_hint_pool', 'schema_prune', 'demo_drop'))
        cfg.model = model
    prompters = old_scale.make_prompters(configs)
    tokenizer = G.AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    dialogs = [
        dict(database_id=d['database_id'], interaction=[dict(utterance=t['utterance'], query='') for t in d['interaction']])
        for d in G.load_dialogues(ds, 'dev')
    ]
    assert (len(dialogs), sum(len(d['interaction']) for d in dialogs)) == EXPECTED[ds]
    if ds == 'sparc':
        restore_expensive_wta_observations()
    signatures = archived_raw_signatures(archive, ds)
    rendered_modes = {'edit', 'chainrw', 'plan2', 'opfirst'}

    def run_slot(job):
        did, slot = job
        out = dest / f'{did}-{slot}.json'
        if out.exists():
            return 'complete', 0
        d = dialogs[did]
        db = d['database_id']
        original = read(archive / ds / f'{did}.json')
        assert str(did) == original['did'] and db == original['db']
        cfg = configs[slot]
        port = 8017 if size == '14' else 8017 + (did + slot) % 2
        llm = None
        if online:
            llm = G.StreamingClient(model, f'http://127.0.0.1:{port}/v1', 'EMPTY', think=cfg.think, retries=1, backoff=0)
            llm._client = llm._client.with_options(max_retries=0, timeout=300)
        client = Client(llm, tokenizer, str(did), cfg, online)
        G.TR._TLS.exclude_db = db if cfg.retrieval_exclude_same_db else None
        G.TR._TLS.partition = tuple(map(int, cfg.retrieval_partition.split('/'))) if cfg.retrieval_partition else None
        G.TR._TLS.excl = None
        state = DialogueState(dialog_id=str(did), db_id=db)
        checkpoint = dest / f'{did}-{slot}.prefix'
        output = read(checkpoint) if checkpoint.exists() else []
        for turn in output:
            state.commit(turn['turn_id'], turn['question'], turn['pred_sql'], turn['response'])
            state.commits[-1].sql_state = turn['sql_state']
        for tid in range(len(output), len(d['interaction'])):
            turn = original['turns'][tid]['arms']['independent']['chains'][slot]
            assert turn['question'] == d['interaction'][tid]['utterance'] and turn['source_slot'] == slot
            old_key = f'{ds}:{did}:{tid}:independent:{slot}'
            valid = len(turn['requests']) == 1 and bool(turn['response'].strip())
            if cfg.gen_mode not in rendered_modes:
                valid = valid and sha(turn['response']) in signatures[old_key]
            elif cfg.chain_shape_fix:
                from mtsql.common import db_path
                from mtsql.gen.shape_fix import fix
                from mtsql.schema.value_index import build_value_map, snap_literals
                extracted = legacy_parser.structured_postprocess(turn['response'], db_path(ds, db, testsuite=True))
                snapped = snap_literals(extracted, build_value_map(db_path(ds, db)))
                # When archival shaping may have overwritten the original surface query,
                # keep only replies with a stable committed SQL under the old parser.
                valid = valid and fix(snapped) == turn['pred_sql']
            client.archive = turn if valid else None
            client.force_fresh = False
            client.last = []
            client.identity = old_key
            try:
                TLS.parsing = []
                trace = G._run_turn(cfg, client, prompters[slot], state, did, d, tid)
                if client.last[0].get('reused_archive') and cfg.gen_mode:
                    if TLS.parsing != [turn['response']]:
                        # The serialized reply does not round-trip through the paradigm.
                        state.commits.pop()
                        if output:
                            write(checkpoint, output)
                        if not online:
                            return 'need_gpu', len(output)
                        client.archive = None
                        client.last = []
                        TLS.parsing = []
                        trace = G._run_turn(cfg, client, prompters[slot], state, did, d, tid)
            except ChangedRequest:
                if output:
                    write(checkpoint, output)
                return 'need_gpu', len(output)
            trace.pop('gold', None)
            assert trace['response'].strip() and len(client.last) == 1
            trace.update(source_slot=slot, requests=client.last, effective_cfg_think=cfg.think, model=model)
            output.append(trace)
        write(out, output)
        if checkpoint.exists():
            checkpoint.unlink()
        if llm is not None:
            llm._client.close()
        return 'complete', len(output)

    with ThreadPoolExecutor(int(os.environ.get('E473_WORKERS', '32'))) as pool:
        jobs = [pool.submit(run_slot, (i, slot)) for i in range(len(dialogs)) for slot in range(7)]
        stats = Counter()
        for job in as_completed(jobs):
            status, n = job.result()
            stats[status] += 1
            stats['turns_processed'] += n
            if (stats['complete'] + stats['need_gpu']) % 250 == 0:
                print(size, ds, dict(stats), flush=True)
    print('DONE', size, ds, dict(stats), flush=True)
    if online:
        assert stats['complete'] == len(dialogs) * 7


if __name__ == '__main__':
    size, dataset = sys.argv[1:3]
    with (HERE / f'generate_{size}_{dataset}.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main(size, dataset, '--online' in sys.argv)
