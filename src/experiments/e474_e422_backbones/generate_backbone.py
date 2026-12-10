"""Generate complete private histories with the e422 prompts and legacy parser."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
from urllib.request import ProxyHandler, build_opener

from download import MODELS, MODEL_ROOT

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
spec = importlib.util.spec_from_file_location('scale_generation', EXPS/'e473_e422_scale/generate.py')
frozen = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = frozen
spec.loader.exec_module(frozen)

G = frozen.G
DATASETS = ('sparc', 'cosql')
NAMES = {'llama_sc7':'Meta-Llama-3.1-8B-Instruct', 'oss':'gpt-oss-20b', 'r1':'DeepSeek-R1-Distill-Llama-8B', 'deepseek7':'DeepSeek-Coder-7B-Instruct-v1.5', 'deepseek':'DeepSeek-Coder-6.7B-Instruct', 'llama':'Meta-Llama-3.1-8B-Instruct'}
CONTEXT = 16384
PRE_PARALLEL_RUNNER = 'a9c758ac3ccca36419dc1f85743ae34b7187bbbe94a92a7ae9f98cf99d40dcd7'
SINGLE_GPU_RUNNER = 'ea0401ecb6df50662a9362188a0c6abc15fe6a5437be29d92c6159eee136cb22'
OSS_RUNNER = '8895476fdcc7dc5546e77e2d3d79c07c6e6c0872fb37480155e8eb1d87c62a0f'
LOCAL_HTTP = build_opener(ProxyHandler({}))


class Client:
    def __init__(self, transport, tokenizer, model, context, default_think, seed=None):
        self.default_think = default_think
        self.seed = seed
        self.transport = transport
        self.tokenizer = tokenizer
        self.model = model
        self.context = context
        self.calls = []
        self.failure = None

    def chat(self, messages, max_tokens=4000, temperature=0.0, top_p=1, think=None):
        if think is None:
            think = self.default_think
        assert temperature == 0 and top_p == 1
        def count(history):
            return len(self.tokenizer.apply_chat_template(history, tokenize=True, add_generation_prompt=True))
        prompt_tokens = count(messages)
        original_tokens = prompt_tokens
        if self.context == 4096 and prompt_tokens >= self.context-256:
            messages = [dict(message) for message in messages]
            # Remove the oldest dialogue pairs to keep the instructions and the current query.
            while len(messages)>2 and prompt_tokens>=self.context-256:
                del messages[1:min(3,len(messages)-1)]
                prompt_tokens=count(messages)
            # If schema and question are packed into one message, retain both ends.
            # The front contains its schema and the end contains the current question.
            while prompt_tokens>=self.context-256:
                content = messages[-1]['content']
                tokens = self.tokenizer.encode(content,add_special_tokens=False)
                remaining = len(tokens) - (prompt_tokens-(self.context-384))
                if remaining<=0:
                    break
                right = min(768,remaining//2)
                clipped = tokens[:remaining-right]+tokens[-right:] if right else tokens[:remaining]
                messages[-1]['content'] = self.tokenizer.decode(clipped,skip_special_tokens=False)
                prompt_tokens=count(messages)
        budget = min(max_tokens, self.context - prompt_tokens - 128)
        if budget < 1:
            self.failure = f'context overflow with {prompt_tokens} prompt tokens'
            raise RuntimeError(self.failure)
        request_hash = G.request_key(messages, budget, {'model':self.model})
        start = time.monotonic()
        for attempt in range(3):
            try:
                native_decode = self.model in (NAMES['deepseek'], NAMES['r1'])
                options = dict(model=self.model, max_tokens=budget, temperature=temperature, top_p=top_p)
                if self.seed is not None:
                    options.update(temperature=0.6, top_p=0.95, seed=self.seed, extra_body={'top_k':20})
                if native_decode:
                    prompt_ids = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
                    result = self.transport.completions.create(prompt=prompt_ids, **options,
                                  extra_body={'return_token_ids': True,'add_special_tokens': False})
                    choice, = result.choices
                    ids = choice.model_extra['token_ids']
                    if self.model == NAMES['r1']:
                        end_thought, = self.tokenizer.encode('</think>', add_special_tokens=False)
                        ids = ids[ids.index(end_thought)+1:] if end_thought in ids else []
                    text = self.tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                else:
                    if self.model == NAMES['oss']:
                        options['reasoning_effort'] = 'medium' if think else 'low'
                    result = self.transport.chat.completions.create(messages=messages, **options)
                    choice, = result.choices
                    text = choice.message.content or ''
                assert result.model == self.model
                self.calls.append(dict(prompt_sha256=request_hash, prompt_tokens=prompt_tokens,
                    max_tokens=budget, requested_tokens=max_tokens, source_prompt_tokens=original_tokens, finish=choice.finish_reason,
                    usage=result.usage.model_dump(), attempt=attempt+1, seconds=round(time.monotonic()-start,3),
                    thought_requested=think, empty=not text.strip()))
                return text
            except Exception as error:
                if attempt == 2:
                    self.failure = repr(error)
                    raise RuntimeError(self.failure) from error
                time.sleep(2*(attempt+1))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(key, port, smoke, datasets=DATASETS):
    repo, dirname = MODELS[key]
    directory = MODEL_ROOT / dirname
    snapshot = frozen.read(directory / 'e474_snapshot.json')
    assert snapshot['repository'] == repo
    model = NAMES[key]
    context = 4096 if key=='deepseek7' else CONTEXT
    url = f'http://127.0.0.1:{port}/v1'
    with LOCAL_HTTP.open(url + '/models', timeout=10) as response:
        assert [m['id'] for m in json.load(response)['data']] == [model]

    os.environ['MTSQL_VALUE_SNAP_POLICY'] = 'legacy'
    G._run_turn.__globals__['structured_postprocess'] = frozen.parser
    tokenizer = G.AutoTokenizer.from_pretrained(str(directory), local_files_only=True)
    worker_local = threading.local()
    if smoke:
        output = HERE / 'smoke' / key
    else:
        output = HERE / key
    output.mkdir(parents=True, exist_ok=True)

    audit = frozen.read(EXPS / 'e394_budget_audit/audit_report.json')
    for ds in datasets:
        if key in ('deepseek7','deepseek') and ds=='cosql' and port==8017 and not smoke:
            import subprocess
            dest = output/ds
            while subprocess.run(['tmux','has-session','-t','=e474_'+key+'_cosql'],
                                 capture_output=True).returncode==0:
                if len(list(dest.glob('*.json')))==293*7:
                    break
                time.sleep(12)
        paths = [frozen.ROOT / 'src/runs' / r['run'] / 'config.yaml' for r in audit['datasets'][ds]['runs'][:7]]
        source = frozen.read(EXPS / f'e396_dev_history/manifest_{ds}.json')
        hashes = {str(p.relative_to(frozen.ROOT)):digest(p) for p in paths}
        assert all(source[k] == v for k,v in hashes.items())
        manifest = dict(model=model, dataset=ds, split='dev', parser='e363 legacy', value_snap='legacy',
                    history='private', configs=hashes, weights=snapshot,
                    parser_hash=digest(Path(frozen.legacy_parser.__file__)), max_context=context,
                    native_chat=True, decode='native_prompt_and_generated_token_ids' if key in ('deepseek','r1') else 'server', temperature=0, cap_margin=128, generation_code=digest(Path(__file__)))
        if key == 'r1':
            manifest['final_answer'] = 'tokens_after_end_think'
        if key == 'llama_sc7':
            manifest.update(configs={str(paths[0].relative_to(frozen.ROOT)):digest(paths[0])},
                            temperature=0.6, top_p=0.95, top_k=20, seeds=list(range(1000,1007)))
        mf = output / f'manifest_{ds}.json'
        if mf.exists():
            prior = frozen.read(mf)
            if prior.get('generation_code') in (SINGLE_GPU_RUNNER, PRE_PARALLEL_RUNNER):
                prior['generation_code'] = manifest['generation_code']
            if key == 'oss' and prior.get('generation_code') == OSS_RUNNER:
                manifest['generation_code'] = OSS_RUNNER
            assert prior == manifest
        else:
            frozen.write(mf, manifest)
        if key == 'llama_sc7':
            paths = [paths[0]] * 7
        configs = [G.RunConfig.from_yaml(str(p)) for p in paths]
        for config in configs:
            assert config.dataset == ds and config.model == 'Qwen3-8B' and config.history_mode == 'response'
            assert not config.demo_drop and not config.component_edit and not config.online_repair
            config.model = model
        prompters = frozen.old_scale.make_prompters(configs)
        dialogs = [
            dict(database_id=d['database_id'], interaction=[
                dict(utterance=t['utterance'], query='') for t in d['interaction']])
            for d in G.load_dialogues(ds, 'dev')
        ]
        assert (len(dialogs),sum(len(d['interaction']) for d in dialogs)) == frozen.EXPECTED[ds]
        if ds == 'sparc':
            frozen.restore_expensive_wta_observations()
        dest = output / ds
        dest.mkdir(exist_ok=True)

        def run(task):
            did, slot = task
            path = dest / f'{did}-{slot}.json'
            if path.exists():
                return {}
            d = dialogs[did]
            cfg = configs[slot]
            db = d['database_id']
            state = frozen.DialogueState(dialog_id=str(did), db_id=db)
            if not hasattr(worker_local,'transport'):
                conn = G.StreamingClient(model,url,'EMPTY',retries=1,think=False)
                worker_local.transport = conn._client.with_options(max_retries=0, timeout=1200 if key in ('deepseek','oss','r1') else 300)
            client = Client(worker_local.transport, tokenizer, model, context, cfg.think,
                            seed=1000+slot if key == 'llama_sc7' else None)
            G.TR._TLS.exclude_db = db if cfg.retrieval_exclude_same_db else None
            G.TR._TLS.partition = tuple(map(int,cfg.retrieval_partition.split('/'))) if cfg.retrieval_partition else None
            G.TR._TLS.excl = None
            trace = []
            for tid in range(len(d['interaction'])):
                client.calls = []
                r = G._run_turn(cfg,client,prompters[slot],state,did,d,tid)
                if client.failure is not None:
                    raise RuntimeError(f'{model} {ds} {did}/{slot}/{tid}: {client.failure}')
                assert client.calls and len(state.commits) == tid+1
                r.pop('gold',None)
                r.update(source_slot=slot, model=model, requests=client.calls)
                trace.append(r)
            frozen.write(path,trace)
            return dict(turns=len(trace),sql=sum(bool(r['pred_sql']) for r in trace),
                        requests=sum(len(r['requests']) for r in trace))

        targets = [0, 7, 13] if smoke else range(len(dialogs))
        # Shuffle databases and slots deterministically to avoid a few late long dialogues holding the queue.
        tasks = [(did,slot) for did in targets for slot in range(7)]
        tasks.sort(key=lambda t:hashlib.sha256(f'{ds}:{t[0]}:{t[1]}'.encode()).digest())
        with ThreadPoolExecutor(int(os.environ.get('E474_WORKERS','44'))) as pool:
            futures = [pool.submit(run,task) for task in tasks]
            totals = Counter()
            for n,f in enumerate(as_completed(futures),1):
                totals.update(f.result())
                if n%100 == 0 or n == len(tasks):
                    print('PROGRESS', model, ds, n, len(tasks), dict(totals), flush=True)
        assert len(list(dest.glob('*.json'))) == len(tasks)
        if smoke:
            probe = [t for p in dest.glob('*.json') for t in frozen.read(p)]
            assert sum(bool(t['pred_sql']) for t in probe) > 0
            if key in ('deepseek','oss','r1'):
                assert sum(t['exec']['status']=='ok' for t in probe) >= len(probe)//2, ds
        print('DONE',model,ds,len(tasks),flush=True)


if __name__ == '__main__':
    selected = (sys.argv[sys.argv.index('--dataset')+1],) if '--dataset' in sys.argv else DATASETS
    assert all(ds in DATASETS for ds in selected)
    main(sys.argv[1],int(sys.argv[2]),'--smoke' in sys.argv,selected)
