"""Delete or replace one donor under a common native history and call budget."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import os
import sys

from run544 import HERE,DUAL,G,Runner,archive,hint,read,write
from empty482 import commit


def public_length(runner, control, treatment):
    # Match the rendered hint length using a non-instructional suffix.
    def size(value):
        return len(runner.tok.encode(value, add_special_tokens=False))
    goal = size(treatment)
    prefix = control+'\n'
    for i in range(goal+1):
        candidate=prefix+' .' * i
        n=size(candidate)
        if n>=goal:
            return candidate if n==goal else prefix+' .' * max(i-1,0)
    return control


def run(ds):
    merged={}
    for panel in ('natural','targeted'):
        for did,item in read(HERE/f'plan_{panel}_{ds}.json').items():
            eligible=[i for i,s in enumerate(item['specs']) if s and s['p7_intent']]
            if eligible:
                merged[did]=(panel,item,eligible[0])
    data=archive(ds,merged)
    target=HERE/'fixed'/ds
    target.mkdir(parents=True,exist_ok=True)
    runner=Runner(ds)
    def item(did,arm):
        path=target/f'{did}-{arm}.json'
        if path.exists():
            return
        panel,specs,tid=merged[did]
        turns=data[did]
        qs=[t[5]['question'] for t in turns]
        db=specs['db']
        spec=specs['specs'][tid]
        private=[commit(t[5]) for t in turns[:tid]]
        state=G.DialogueState(dialog_id=did,db_id=db,commits=private)
        own=private[-1].pred_sql if private else ''
        mode='public' if arm=='public_matched' else arm
        text,fences=hint(ds,db,mode,spec,own)
        if arm=='public_matched':
            aligned,_=hint(ds,db,'aligned',spec,own)
            text=public_length(runner,text,aligned)
        row=runner.generate(did,db,qs,tid,state,text)
        write(path,dict(row,did=did,tid=tid,db=db,panel=panel,arm=arm,retain=fences))
    try:
        with ThreadPoolExecutor(int(os.environ.get('WORKERS','18'))) as pool:
            jobs=[pool.submit(item,did,arm) for did in merged for arm in (*DUAL,'native','public_matched')]
            for i,f in enumerate(as_completed(jobs),1):
                f.result()
                if i%10==0 or i==len(jobs):
                    print(ds,'fixed',i,len(jobs),flush=True)
    finally:
        runner.close()

if __name__=='__main__':
    run(sys.argv[1])
