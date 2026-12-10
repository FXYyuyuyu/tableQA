"""Context sizing only, with no model requests and no empirical labels."""
import importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('contrast_context',H/'generate.py');G=importlib.util.module_from_spec(spec);spec.loader.exec_module(G)

def main():
    from transformers import AutoTokenizer
    from mtsql.planning import transition as TR
    tok=AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True);checks={}
    class Fake:
        def chat(self,*_,**__):return 'SQL: SELECT 1'
    for ds in ['sparc','cosql']:
        cfg=G.RunConfig.from_yaml(str(H/f'cfg_{ds}.yaml'));TR._DROP=set(json.loads(Path(cfg.demo_drop).read_text()));pr=G.make_prompter(cfg);rows=list(map(json.loads,(H/f'pool_input_{ds}.jsonl').read_text().splitlines()));teacher={(t['did'],t['tid']):t for t in rows};banks={m:list(map(json.loads,(H/n).read_text().splitlines())) for m,n in [('positive_only','bank_positive.jsonl'),('single_contrast','bank_single.jsonl'),('pool_contrast','bank_pool.jsonl')]}
        chosen={t['did']+'|'+str(t['tid']) for t in sorted(rows,key=lambda t:t['tid'],reverse=True)[:24]}|{t['did']+'|'+str(t['tid']) for t in sorted(rows,key=lambda t:sum(map(len,t['sqls']))+len(t['q']),reverse=True)[:24]};maximum=0;minimum=6000;failures=[];hits=0
        for key in sorted(chosen):
            did,j=key.split('|');j=int(j);t=teacher[(did,j)];TR._TLS.exclude_db=t['db'];TR._TLS.partition=None;TR._TLS.excl=None;TR._TLS.cur_key=key;inter=[dict(utterance=teacher[(did,i)]['q'],query='SQL: '+teacher[(did,i)]['sqls'][0]) for i in range(j)]+[dict(utterance=t['q'])];messages=pr.build(t['db'],inter);client=G.ArmClient(Fake(),tok,teacher,banks);client.did=did;client.tid=j;client.previous=[x['utterance'] for x in inter[:-1]]
            for mode in G.MODES:
                client.mode=mode;client.last=[]
                try:
                    client.chat(messages);v=client.last[-1];maximum=max(maximum,v.get('prompt_tokens',0));minimum=min(minimum,v.get('max_tokens',6000));hits+=bool(v.get('resource_case'))
                except Exception as exc:failures.append(dict(key=key,mode=mode,error=repr(exc)))
        checks[ds]=dict(contexts=len(chosen),max_prompt_tokens=maximum,min_output_budget=minimum,resource_exposures=hits,failures=failures)
    value=dict(no_model_requests=True,no_accuracy_evaluated=True,history_definition='Context sizing with original slot0 SQL history, not new generated histories',datasets=checks)
    (H/'context_preflight.json').write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value))
    assert not any(x['failures'] for x in checks.values())

if __name__=='__main__':main()
