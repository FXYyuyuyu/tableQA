"""Matched first-turn calls on a fixed training panel."""
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / 'e394_budget_audit'))
from measure import G, make_prompters
import generate_full as gen
import stream_transport

ROOT = OUT.parents[2]
SLOTS = (2, 6)

def panel(ds, count):
    return sorted(range(count), key=lambda i: hashlib.sha256(f'e400|{ds}|{i}'.encode()).digest())[:96]

def instruction(slot, schema):
    tables = schema['table_names_original']
    columns = schema['column_names_original']
    def field(index):
        table, column = columns[index]
        return tables[table] + '.' + column
    if slot == 2:
        edges = ', '.join(f'{field(a)} -> {field(b)}' for a,b in schema['foreign_keys'])
        return ('Before answering this first question, check the intended unit of one result row. '
                'If joining tables, verify both endpoints using the declared foreign keys below. '
                'Check whether the join duplicates the entities asked for. Use only necessary links. '
                'Declared foreign keys: ' + (edges or '(none listed)'))
    catalog = '; '.join(t + '(' + ', '.join(c for j,c in columns if j==i) + ')' for i,t in enumerate(tables))
    return ('Before answering this first question, map each explicitly requested output to its source column. '
            'Distinguish the requested fields from fields used only to filter, order or connect rows. '
            'If whole records are requested preserve that scope. Check ownership against this exact catalog: ' + catalog)

class Client(gen.Client):
    def chat(self,messages,**kwargs):
        if self.note:
            messages = [*messages[:-1], dict(messages[-1],content=messages[-1]['content']+'\n\n'+self.note+'\nKeep the original response format.')]
        return super().chat(messages,**kwargs)

def main(ds, output=OUT, select_panel=panel):
    stream_transport.H = output
    cfgs = [G.RunConfig.from_yaml(str(ROOT/'src/runs'/gen.RUNS[ds][k]/'config.yaml')) for k in SLOTS]
    prompts = dict(zip(SLOTS,make_prompters(cfgs)))
    tok = G.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    ids = json.loads((ROOT/cfgs[0].dialog_ids).read_text())
    raw = G.load_dialogues(ds, 'train')
    schemas = {s['db_id']:s for s in json.loads((ROOT/'data'/ds/'tables.json').read_text())}
    assert cfgs[0].demo_drop==cfgs[1].demo_drop
    G.TR._DROP=set(json.loads((ROOT/cfgs[0].demo_drop).read_text())) if cfgs[0].demo_drop else set()
    dest = output / ds
    dest.mkdir(exist_ok=True)
    def one(i,k,mode):
        path = dest / f'{i}-{k}-{mode}.json'
        if path.exists(): return
        cfg = cfgs[SLOTS.index(k)]
        d = raw[ids[i]]
        db = d['database_id']
        q = d['interaction'][0]['utterance']
        dialogue = dict(database_id=db,interaction=[dict(utterance=q,query='')])
        G.TR._TLS.exclude_db=db if cfg.retrieval_exclude_same_db else None
        G.TR._TLS.partition=tuple(map(int,cfg.retrieval_partition.split('/'))) if cfg.retrieval_partition else None
        G.TR._TLS.excl=None
        llm=G.StreamingClient('Qwen3-8B',f'http://127.0.0.1:{8017+(i+k//2)%2}/v1','EMPTY',think=cfg.think)
        c=Client(llm,tok,str(i),{},{}); c.note=instruction(k,schemas[db]) if mode=='schema' else ''
        c.valid_seed={}; c.cfg_think=cfg.think; c.identity=f'{ds}:{i}:0:{mode}:{k}'; c.last=[]
        tr=G._run_turn(cfg,c,prompts[k],G.DialogueState(str(i),db),i,dialogue,0)
        assert c.last and tr['response'].strip()
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(did=str(i),source_id=ids[i],db=db,q=q,slot=k,arm=mode,sql=tr['pred_sql'],response=tr['response'],requests=c.last)))
        tmp.replace(path)
    with ThreadPoolExecutor(12) as pool:
        jobs=[pool.submit(one,i,k,mode) for i in select_panel(ds,len(ids)) for k in SLOTS for mode in ('control','schema')]
        for n,f in enumerate(as_completed(jobs),1):
            f.result()
            if n%32==0: print(ds,n,len(jobs),flush=True)

if __name__=='__main__':main(sys.argv[1])
