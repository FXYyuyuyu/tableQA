from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re,requests,sys,time,json
H=Path(__file__).resolve().parent;E=H.parent
sys.path.insert(0,str(E/'e469_dialogue_dimensions'))
from engine import compose,select,execute,exp
sys.path.insert(0,str(E/'e466_candidate_design'))
from generate_design import g,prompter
COMMON='You review a current SQLite draft for the last user request. The previous submitted query may help with references. A literal or output column mentioned earlier can be superseded. Keep a correct draft. Output only the requested single-line fields.'
RULE={'factor':'''Check two decisions separately: which records and grouping unit the current request uses, and which result fields it asks to display. Emit:
ROWS: SAME or a complete alternative SQL with the intended FROM/WHERE/grouping/ordering
VIEW: SAME or SELECT followed only by the intended output expressions (no FROM); use aliases of the draft where possible
PICK: BASE, ROWS, VIEW, or BOTH
The compiler forms ROWS by retaining the draft SELECT on your new query body, VIEW by changing just the draft SELECT, and BOTH by applying both edits. Choose only the changes the user needs.''',
      'flat':'''Consider an alternative complete SQL for the current user request. Emit:
ALT: SAME or the complete revised query
PICK: BASE or ALT
Choose the revision only when it answers the user better.'''}
def decode(text,arm,base,path):
    fields={m[1].upper():m[2].strip() for m in re.finditer(r'(?im)^\s*(ROWS|VIEW|PICK|ALT):[ \t]*(.+)$',text)}
    opts={'BASE':base};b=select(base)
    if arm=='flat':
        if execute(path,fields.get('ALT','')) is not None:opts['ALT']=fields['ALT']
    elif isinstance(b,exp.Select):
        r=select(fields.get('ROWS',''));v=fields.get('VIEW','')
        if v.upper()=='SAME':v=''
        if isinstance(r,exp.Select):
            src=r.copy();src.set('expressions',[x.copy() for x in b.expressions]);src.set('distinct',b.args['distinct'].copy() if b.args.get('distinct') else None)
            x=src.sql(dialect='sqlite')
            if execute(path,x) is not None:opts['ROWS']=x
        if v:
            for name,body in [('VIEW',b),('BOTH',r)]:
                if name=='BOTH' and not isinstance(body,exp.Select):continue
                x=compose(body,v)
                if x and execute(path,x) is not None:opts[name]=x
        if 'BOTH' not in opts:
            same_rows=fields.get('ROWS','').upper()=='SAME'
            same_view=fields.get('VIEW','').upper()=='SAME'
            if same_rows and 'VIEW' in opts:opts['BOTH']=opts['VIEW']
            elif same_view and 'ROWS' in opts:opts['BOTH']=opts['ROWS']
            elif same_rows and same_view:opts['BOTH']=base
    pick=fields.get('PICK','').strip(' .').upper()
    return opts.get(pick,base),opts,pick
def ask(arm,qs,db,ddl,base,prev,did):
    msg='Schema:\n'+ddl+'\nEarlier user questions:\n'+'\n'.join(qs[:-1])+'\nPrevious submission:\n'+prev+'\nCurrent draft:\n'+base+'\nLatest user request:\n'+qs[-1]
    body=dict(model='Qwen3-8B',messages=[dict(role='system',content=COMMON+' '+RULE[arm]),dict(role='user',content=msg)],temperature=0,top_p=1,max_tokens=640,chat_template_kwargs=dict(enable_thinking=False))
    key=g.digest(body);dest=H/'requests'/(key+'.json')
    with g.LOCKS[int(key[:5],16)%len(g.LOCKS)]:
        if not dest.exists():
            for n in range(3):
                try:
                    res=requests.post(f'http://127.0.0.1:{8017+int(did)%2}/v1/chat/completions',json=body,timeout=150);res.raise_for_status();break
                except requests.RequestException:
                    if n==2:raise
                    time.sleep(1+n)
            reply=res.json();assert reply['model']=='Qwen3-8B'
            g.write(dest,dict(body=body,text=reply['choices'][0]['message']['content'],usage=reply['usage']))
    return key,g.read(dest)['text']
def work(ds,d,ddl):
    dst=H/'final'/f"{ds}-{d['did']}.json"
    if dst.exists():return
    db=d['db'];path=g.ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    history={};out=[]
    for j,(q,base) in enumerate(zip(d['qs'],d['drafts'])):
        r=dict(did=d['did'],tid=j,db=db,q=q,arms={'anchor':dict(chosen=base,candidates={'BASE':base})})
        for arm in ('factor','flat'):
            chosen=base;opts={'BASE':base};pick='BASE';key=None
            if j:
                key,text=ask(arm,d['qs'][:j+1],db,ddl,base,history[arm],d['did'])
                chosen,opts,pick=decode(text,arm,base,path)
            history[arm]=chosen;r['arms'][arm]=dict(chosen=chosen,candidates=opts,pick=pick,request=key)
        out.append(r)
    g.write(dst,out)
def main():
    for sub in ('final','requests'):(H/sub).mkdir(exist_ok=True)
    seen={r['db'] for ds in ('sparc','cosql') for r in g.read(E/'e469_dialogue_dimensions'/f'panel_{ds}.json')}
    seen.update(['program_share','gymnast','game_1','loan_1','music_2'])
    for ds in ('cosql','sparc'):
        used=set(seen);panel=[]
        arc=map(json.loads,(E/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open())
        for r in sorted(arc,key=lambda r:g.digest(['e470',ds,r['did']])):
            if r['db'] in used or len(r['turns'])<2:continue
            seq=[t['arms']['independent']['chains'][0] for t in r['turns']]
            panel.append(dict(did=r['did'],db=r['db'],qs=[x['question'] for x in seq],drafts=[x['pred_sql'] for x in seq]))
            used.add(r['db'])
            if len(panel)==30:break
        g.write(H/f'panel_{ds}.json',panel);pp=prompter(ds)
        ddl={d['db']:pp._pm.get_db_prompt(pp._args,d['db']) for d in panel}
        with ThreadPoolExecutor(24) as pool:list(pool.map(lambda d:work(ds,d,ddl[d['db']]),panel))
if __name__=='__main__':main()
