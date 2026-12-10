"""One SQL proposal per receiving slot, with its private prior SQL never removed."""
import concurrent.futures,sys,re
from common516 import HERE,read,save
def messages(r,arm):
    ctx=dict(r['ctx'])
    if arm!='blind':ctx['previous_execution_state']=r['msgs'][arm]
    import json
    return [dict(role='system',content='Answer the latest user question in SQLite. Previous predictions and previous execution states are provisional. Resolve references using the dialogue. Return a single complete fenced SQL query and no explanation.'),dict(role='user',content=json.dumps(ctx))]
def extract(text):
    matches=re.findall(r'```(?:sql|sqlite)?\s*(.*?)```',text,re.S|re.I)
    if matches:return matches[-1].strip()
    s=re.sub(r'^\s*```(?:sql|sqlite)?\s*','',text,flags=re.I).strip()
    return s if re.match(r'^(select|with)\b',s,re.I) else ''
if __name__=='__main__':
    size=sys.argv[1];jobs=[(ds,r,a) for ds in ('sparc','cosql') for r in read(HERE/f'fork_{ds}.json') for a in ('blind','private','peer')]
    path=HERE/f'generated_{size}.json';out=read(path) if path.exists() else {}
    jobs=[(d,r,a) for d,r,a in jobs if f"{d}-{r['i']}-{a}" not in out]
    if size=='4b':
        from cpu_model516 import torch,tok,model
        tok.padding_side='left'
        jobs.sort(key=lambda z:len(str(z[1]['ctx'])))
        with torch.inference_mode():
            for i in range(0,len(jobs),8):
                batch=jobs[i:i+8]
                texts=[tok.apply_chat_template(messages(r,a),tokenize=False,add_generation_prompt=True,enable_thinking=False) for _,r,a in batch]
                inp=tok(texts,padding=True,add_special_tokens=False,return_tensors='pt')
                ids=model.generate(**inp,do_sample=False,max_new_tokens=192,pad_token_id=tok.pad_token_id)
                replies=tok.batch_decode(ids[:,inp.input_ids.shape[1]:],skip_special_tokens=True)
                for (ds,r,a),s in zip(batch,replies):out[f"{ds}-{r['i']}-{a}"]=dict(sql=extract(s),raw=s)
                save(path,out);print(len(out),flush=True)
    else:
        import httpx
        with httpx.Client(trust_env=False,timeout=160) as client:
            def one(job):
                ds,r,a=job
                resp=client.post(f"http://127.0.0.1:{8017+r['i']%2}/v1/chat/completions",json=dict(model='Qwen3-8B',temperature=0,top_p=1,max_tokens=192,chat_template_kwargs=dict(enable_thinking=False),messages=messages(r,a)));resp.raise_for_status()
                s=resp.json()['choices'][0]['message']['content'];return f"{ds}-{r['i']}-{a}",dict(sql=extract(s),raw=s)
            with concurrent.futures.ThreadPoolExecutor(14) as pool:out.update(pool.map(one,jobs))
        save(path,out)
