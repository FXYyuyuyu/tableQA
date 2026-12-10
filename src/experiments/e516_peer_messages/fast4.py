"""Identical Qwen3 chat inputs with a local CPU GGUF Q8_0 runner."""
import json,urllib.request
from generate import messages,extract
from common516 import HERE,read,save
def main():
    out={};path=HERE/'generated_4bq8.json'
    if path.exists():out=read(path)
    for ds in ('sparc','cosql'):
        for r in read(HERE/f'fork_{ds}.json'):
            for a in ('blind','private','peer'):
                k=f"{ds}-{r['i']}-{a}"
                if k in out:continue
                prompt=''.join('<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n' for m in messages(r,a))+'<|im_start|>assistant\n<think>\n\n</think>\n\n'
                data=dict(model='peer516',prompt=prompt,raw=True,stream=False,options=dict(temperature=0,num_predict=192,num_gpu=0,num_thread=8,num_ctx=4096,stop=['<|im_end|>']))
                req=urllib.request.Request('http://127.0.0.1:19164/api/generate',data=json.dumps(data).encode(),headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=200) as res:reply=json.load(res)
                out[k]=dict(sql=extract(reply['response']),raw=reply['response'],tokens=reply['eval_count']);save(path,out)
if __name__=='__main__':main()
