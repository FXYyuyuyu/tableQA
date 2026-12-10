from cpu_model516 import H,torch,tok,model,json,time
key_tokens=[tok.encode(x,add_special_tokens=False)[0] for x in ('A','B')]
assert all(len(tok.encode(x,add_special_tokens=False))==1 for x in ('A','B'))
with torch.inference_mode():
    for ds in ('sparc','cosql'):
        path=H/f'prompts_{ds}.json'
        deadline=time.monotonic()+900
        while not path.exists():
            if time.monotonic()>deadline:raise RuntimeError(f'missing {path}')
            time.sleep(2)
        out=[];cache={}
        for item in json.loads(path.read_text()):
            arm_results={}
            for arm,msg in item['messages'].items():
                odds=[]
                for reverse in (False,True):
                    options=item['choices'][::-1] if reverse else item['choices']
                    payload=dict(dialogue=item['questions'],prior_result=msg,A=options[0],B=options[1])
                    messages=[dict(role='system',content='Select the SQLite query which answers the last user question in its dialogue. Earlier predicted results may be wrong. Answer A or B only.'),dict(role='user',content=json.dumps(payload))]
                    prompt=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
                    if prompt not in cache:
                        ids=tok(prompt,return_tensors='pt',add_special_tokens=False).input_ids
                        scores=model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1,key_tokens].float()
                        cache[prompt]=float(scores[1]-scores[0])
                    odds.append(cache[prompt]*(-1 if reverse else 1))
                arm_results[arm]=dict(odds=odds,pick=int(sum(odds)>0),agrees=all(x>0 for x in odds) or all(x<0 for x in odds))
            out.append(dict(i=item['i'],votes=arm_results))
            f=H/f'cpu4_{ds}.json';f.write_text(json.dumps(out));print(ds,len(out),flush=True)
