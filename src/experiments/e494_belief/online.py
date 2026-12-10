"""Paired auxiliary generation on a label-blind hash panel."""
import sys,json,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import httpx
H=Path(__file__).resolve().parent
X=H.parent
ARGS=sys.argv[1:].copy()
sys.path.insert(0,str(next(X.glob('e491_*'))))
from generate491 import waves,mirror,write,read
from common479 import groups
ARMS=('blind','first','both')
def suffix():return '_native' if '--native' in ARGS else '_full' if '--full' in ARGS else ''
def run(ds):
    panel=[];prev=None
    for r in mirror(ds):
        if not r['tid']:prev=None;qs=[]
        qs.append(r['q'])
        g=groups(ds,r['db'],r['sqls'])
        if prev and len(prev)>=2 and len(g)>=2 and len(g[0])-len(g[1])<=1:
            panel.append(dict(i=r['index'],did=r['did'],tid=r['tid'],db=r['db'],q=qs.copy(),prior=prev[:2]))
        prev=[dict(votes=len(s),sql=r['sqls'][s[0]]) for s in g]
    panel.sort(key=lambda r:hashlib.sha256(f"494/{ds}/{r['did']}/{r['tid']}".encode()).digest())
    eligible=len(panel)
    if '--full' not in ARGS:panel=panel[:48]
    generate(ds,panel,eligible,'panel_'+ds+suffix())
def generate(ds,panel,eligible,manifest):
    folder=H/'requests'/ds;folder.mkdir(parents=True,exist_ok=True)
    with httpx.Client(timeout=240,trust_env=False) as client,ThreadPoolExecutor(20) as pool:
        def one(job):
            r,arm=job
            packets=[]
            for item in r['prior'][:ARMS.index(arm)]:
                packet=waves.packet(ds,r['db'],item['sql'])
                packets.append(dict(votes=item['votes'],**{k:v for k,v in packet.items() if k!='sql'}))
            body=dict(model='Qwen3-8B',temperature=0,top_p=1,max_tokens=640,chat_template_kwargs=dict(enable_thinking=False),
                      messages=[dict(role='system',content='Write only one SQLite SELECT for the latest question. Previous candidate outputs are observations on this database. Use them only if the new question depends on them.'),
                      dict(role='user',content=json.dumps(dict(schema=waves.ddl(ds,r['db']),questions=r['q'],previous_observations=packets),ensure_ascii=False))])
            port=8017+int(r['did'])%2
            key=hashlib.sha256(json.dumps([port,body],sort_keys=True).encode()).hexdigest()
            path=folder/(key+'.json')
            if not path.exists():
                resp=client.post(f'http://127.0.0.1:{port}/v1/chat/completions',json=body);resp.raise_for_status()
                data=resp.json();choice=data['choices'][0]
                write(path,dict(sql=waves.parse_sql(choice['message']['content'] or ''),finish=choice['finish_reason'],usage=data['usage']))
            return r['i'],arm,key
        by={r['i']:r for r in panel}
        for i,arm,key in pool.map(one,[(r,a) for r in panel for a in ARMS]):by[i].setdefault('requests',{})[arm]=key
    write(H/(manifest+'.json'),dict(eligible=eligible,rows=panel))
    return panel
if __name__=='__main__':run(ARGS[0])
