"""Measure actual server usage on a fixed six-question first-turn panel."""
import importlib.util
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
spec = importlib.util.spec_from_file_location("history_smoke", H.parent / "e392_history_factorial/smoke.py")
sys.path.insert(0, str(H.parent / "e392_history_factorial"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
G = module.G

class Meter(G.StreamingClient):
    def chat(self, messages, max_tokens=4000, temperature=0.0, top_p=1, think=None):
        effective_think = self.think if think is None else think
        options = dict(model=self.model, messages=messages, max_tokens=max_tokens,
                       temperature=temperature, top_p=top_p,
                       extra_body={"chat_template_kwargs": {"enable_thinking": effective_think}})
        if self.seed is not None:
            options.update(temperature=0.6, top_p=0.95, seed=self.seed)
            options["extra_body"]["top_k"] = 20
        start = time.monotonic()
        usage = None
        pieces = []
        finish = None
        with self._client.chat.completions.create(**options, stream=True,
                stream_options={"include_usage": True}) as stream:
            for item in stream:
                if time.monotonic() - start > 1200:
                    raise TimeoutError("request duration exceeded 1200 seconds")
                if item.usage is not None:
                    usage = item.usage.model_dump()
                for choice in item.choices:
                    pieces.append(choice.delta.content or "")
                    finish = choice.finish_reason or finish
        if usage is None or not "".join(pieces).strip():
            raise RuntimeError("server returned no usage or empty response")
        self.measurements.append(dict(usage=usage, seconds=time.monotonic()-start,
                                      finish=finish, think=effective_think))
        return "".join(pieces)

def make_prompters(configs):
    from util.prompt import PromptMaker
    assert all(c.prompt_mode == "structured" for c in configs)
    original_init = PromptMaker.__init__
    stores = {}
    def shared_init(self, args):
        key = (args.dataset, args.api_doc, args.pf, args.content)
        if key not in stores:
            original_init(self, args)
            stores[key] = self.db_prompts
        else:
            self.db_prompts = stores[key]
    PromptMaker.__init__ = shared_init
    try:
        return [G.make_prompter(c) for c in configs]
    finally:
        PromptMaker.__init__ = original_init


def main():
    dataset_filter = sys.argv[1] if len(sys.argv) > 1 else None
    full_dialogue = "--full-dialogue" in sys.argv[2:]
    output = H.parent / "e395_history_and_cost" if full_dialogue else H
    audit = json.loads((H / "audit_report.json").read_text())
    if dataset_filter:
        audit["datasets"] = {dataset_filter: audit["datasets"][dataset_filter]}
    tasks = []
    manifest = []
    for dataset, data in audit["datasets"].items():
        raw = G.load_dialogues(dataset, "dev")
        configs = [G.RunConfig.from_yaml(str(R / "src/runs" / r["run"] / "config.yaml"))
                   for r in data["runs"][:7]]
        # The structured prompter only reads PromptMaker's schema/content
        # store. Its constructor would otherwise load every DB seven times.
        prompters = make_prompters(configs)
        seen = set()
        for did, dialogue in enumerate(raw):
            db = dialogue["database_id"]
            if db in seen:
                continue
            seen.add(db)
            question = dialogue["interaction"][0]["utterance"]
            utterances = [t["utterance"] for t in dialogue["interaction"]] if full_dialogue else [question]
            manifest.append(dict(dataset=dataset, did=did, db=db, question=question, turns=len(utterances)))
            tasks.extend((dataset,did,db,utterances,"seven",k,c,p)
                         for k,(c,p) in enumerate(zip(configs,prompters)))
            tasks.extend((dataset,did,db,utterances,"sc8",k,configs[0],prompters[0])
                         for k in range(8))
            if len(seen) == 3:
                break
    (output / f"panel_manifest_{dataset_filter or 'all'}.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    assert len(tasks) == 45 * len(audit["datasets"])
    # All these dev configs have the same drop filter, so the threaded client
    # does not change the retrieval module's process-wide filter per request.
    drops = {c.demo_drop for *_,c,p in tasks}
    if len(drops) != 1:
        raise RuntimeError("different demo drop filters require separate workers")
    drop = drops.pop()
    G.TR._DROP = set(json.loads((R / drop).read_text())) if drop else set()
    def run(task):
        dataset,did,db,utterances,arm,k,cfg,p = task
        G.TR._TLS.exclude_db = db if cfg.retrieval_exclude_same_db else None
        partition = cfg.retrieval_partition
        G.TR._TLS.partition = tuple(map(int, partition.split("/"))) if partition else None
        G.TR._TLS.excl = None
        client = Meter("Qwen3-8B", f"http://127.0.0.1:{8017+(did+k)%2}/v1",
                       "EMPTY", retries=1, backoff=0, think=cfg.think)
        client._client = client._client.with_options(max_retries=0, timeout=300)
        client.seed = None if arm == "seven" else 1000+k
        client.measurements = []
        dialogue = dict(database_id=db, interaction=[dict(utterance=q,query="") for q in utterances])
        state = G.DialogueState(dialog_id=str(did),db_id=db)
        for tid in range(len(utterances)):
            start = len(client.measurements)
            G._run_turn(cfg,client,p,state,did,dialogue,tid)
            assert len(client.measurements) > start
            for request in client.measurements[start:]:
                request["tid"] = tid
        assert client.measurements
        return dict(dataset=dataset,did=did,db=db,arm=arm,slot_or_seed=k,
                    requests=client.measurements)
    path = output / f"measurements_{dataset_filter or 'all'}.jsonl"
    results = {}
    if path.exists():
        for row in map(json.loads,path.read_text().splitlines()):
            results[row["dataset"],row["did"],row["arm"],row["slot_or_seed"]] = row
    with ThreadPoolExecutor(12 if full_dialogue else 4) as pool:
        futures = [pool.submit(run,t) for t in tasks if (t[0],t[1],t[4],t[5]) not in results]
        for future in as_completed(futures):
            row = future.result()
            with path.open("a") as out:
                out.write(json.dumps(row)+"\n")
            results[row["dataset"],row["did"],row["arm"],row["slot_or_seed"]] = row
            print("COMPLETE",len(results),"/",len(tasks),flush=True)
    assert len(results) == len(tasks)
    report = {}
    for dataset in audit["datasets"]:
        report[dataset] = {}
        for arm in ["seven","sc8"]:
            requests = [r for x in results.values() if x["dataset"]==dataset and x["arm"]==arm for r in x["requests"]]
            report[dataset][arm] = dict(questions=sum(row["turns"] for row in manifest if row["dataset"] == dataset),calls=len(requests),
                prompt_tokens=sum(r["usage"]["prompt_tokens"] for r in requests),
                completion_tokens=sum(r["usage"]["completion_tokens"] for r in requests),
                summed_request_seconds=sum(r["seconds"] for r in requests))
    (output / f"measurement_report_{dataset_filter or 'all'}.json").write_text(json.dumps(report,indent=2))

if __name__ == "__main__":
    main()
