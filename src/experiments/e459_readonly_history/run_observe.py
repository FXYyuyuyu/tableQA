"""Publish observations of a prediction to a turn-scoped read-only memory."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import lru_cache
from pathlib import Path
import json,re,sys,sqlite3,time
from sqlglot import parse_one,exp,errors
H=Path(__file__).resolve().parent
E=H.parent
sys.path.insert(0,str(E/'e438_rowset_generation'))
import generate as g
CUE=re.compile(r"\b(those|these|them|their|they|its|that|previous|same|among|also|instead|how about|what about|of the above)\b",re.I)
ARMS=('plain','own','shared','sql')
@lru_cache(10000)
def observe(path,sql):
    packet=dict(status='no_prediction')
    if not sql:return packet
    try:t=parse_one(sql,read='sqlite')
    except errors.SqlglotError:t=None
    if not isinstance(t,exp.Query):return dict(status='unsupported')
    tables=sorted({x.name for x in t.find_all(exp.Table)})
    # Describe what the prediction tested, without conveying its literal values.
    predicates=[]
    for node in t.find_all(exp.Predicate):
        predicates.append([node.key,sorted({c.sql(dialect='sqlite') for c in node.find_all(exp.Column)})])
    packet=dict(tables=tables,predicates=predicates[:10])
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as con:
        deadline=time.monotonic()+2
        con.set_progress_handler(lambda:int(time.monotonic()>deadline),10000)
        try:
            cur=con.execute(sql)
            names=[c[0] if re.fullmatch(r'[A-Za-z_][\w ]*',c[0]) else '(expression)' for c in cur.description]
            # Count result records, independently of the number of cells in each record.
            n=len(cur.fetchmany(1001))
            return dict(packet,status='ok',output_labels=names,**({'row_count':n} if n<1001 else {'rows_at_least':1001}))
        except sqlite3.Error as e:return dict(packet,status='unverified_timeout' if 'interrupt' in str(e).lower() else 'execution_failed')
def run(ds,d,raw,cfg,pp,tok):
    dst=H/'dialogs'/f"mirror-{ds}-{d['did']}.json"
    if dst.exists():return
    states={a:g.DialogueState(str(d['did']),d['db']) for a in ARMS};out=[]
    path=g.ROOT/'data'/ds/'database'/d['db']/(d['db']+'.sqlite')
    for j,q in enumerate(d['qs']):
        cs=raw['turns'][j]['arms']['independent']['chains'];assert cs[2]['question']==q
        arms={}
        for a,st in states.items():
            evidence=[];note=''
            if not j:
                tr=cs[2];sql=tr['pred_sql'];st.commit(j,q,sql,tr['response'])
            else:
                prev=st.commits[-1].pred_sql
                if CUE.search(q) and a!='plain':
                    own=observe(path,prev);peer_sql=raw['turns'][j-1]['arms']['independent']['chains'][0]['pred_sql'];peer=observe(path,peer_sql)
                    evidence.append(dict(source='P3 (your prediction)',turn=j,observation=own))
                    if a in ('shared','sql') and own!=peer:
                        item=dict(source='P1 (another prediction)',turn=j,observation=peer)
                        if a=='sql' and peer['status']=='ok':item['executed_SQL']=peer_sql
                        evidence.append(item)
                    note='Read-only observations from the preceding turn on this database. They describe predictions and do not establish the intended answer. An empty result may be correct. Use only what the current question refers to.\n'+json.dumps(evidence)+'\n'
                st._fb_note=note
                client=g.P3Client(tok,8017+int(d['did'])%2,lambda k,m,b,p:g.request(k,m,b,p,H))
                response=g.edit(cfg,client,pp,st,d['db'],q,None)
                sql=g.snap_literals(g.structured_postprocess(response,str(path)),g.build_value_map(str(path)));st.commit(j,q,sql,sql)
            arms[a]=dict(sql=sql,evidence=evidence)
        out.append(dict(did=d['did'],tid=j,db=d['db'],q=q,arms=arms))
    g.write(dst,out)
def main():
    for n in ('dialogs','requests'):(H/n).mkdir(exist_ok=True)
    tok=g.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    for ds in g.RUNS:
        raw={r['did']:r for r in map(json.loads,(E/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open())}
        panel=[];seen=set()
        for d in sorted(raw.values(),key=lambda r:g.digest(['e459',ds,r['did']])):
            qs=[t['arms']['independent']['chains'][2]['question'] for t in d['turns']]
            if d['db'] not in seen and any(map(CUE.search,qs[1:])):
                panel.append(dict(did=d['did'],db=d['db'],qs=qs));seen.add(d['db'])
            if len(panel)==40:break
        g.write(H/f'panel_mirror_{ds}.json',panel)
        cfg=g.RunConfig.from_yaml(str(g.ROOT/'src/runs'/g.RUNS[ds]/'config.yaml'));pp=g.make_prompter(cfg)
        with ThreadPoolExecutor(20) as pool:list(pool.map(lambda d:run(ds,d,raw[d['did']],cfg,pp,tok),panel))
        print(ds,len(panel),flush=True)
if __name__=='__main__':main()
