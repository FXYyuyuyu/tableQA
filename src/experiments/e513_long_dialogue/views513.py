import concurrent.futures,json,re
import httpx
from build513 import DOMAINS
from run513 import HERE,MODES,select,execute,grade,query
def bind(sql,table,key,anchor):
    if not re.search(r'\b'+table+r'\b',sql,re.I):
        return sql
    anchor=anchor.strip().rstrip(';')
    sql=sql.strip().rstrip(';')
    if not re.match(r'^(select|with)\b',anchor,re.I) or not re.match(r'^(select|with)\b',sql,re.I):return ''
    return f'WITH {table}({key}) AS ({anchor}) SELECT * FROM ({sql})'
def main():
    docs=json.loads((HERE/'dialogues.json').read_text())
    base={(r['family'],r['condition'],r['turn']-1):r for r in json.loads((HERE/'predictions.json').read_text()) if r['arm']=='base'}
    assert len(base)==sum(len(d['turns']) for d in docs)
    ids={d[0]:d[3] for d in DOMAINS};out=[]
    def one(d):
        ts=d['turns'];q=ts[-1]['q'];db=d['db'];family=d['family'];cond=d['condition']
        label=re.search(r'Back to the ([^:]+):',q).group(1);table=label.replace(' ','_');key=ids[db]
        pos=next(i for i,t in enumerate(ts[:-1]) if 'the '+label+',' in t['q'])
        anchor=base[family,cond,pos]['sqls']
        w=select(db,anchor);sigs=[execute(db,0,s) for s in anchor]
        majority=w is not None and sigs[w][0]==1 and sigs.count(sigs[w])>=4
        ctx=dict(schema=d['ddl'],available_relation=f'{table}({key} INTEGER): the member IDs of the {label} defined earlier in this dialogue.',earlier_questions=[t['q'] for t in ts[:-1]],current_request=q)
        def generate(k):
            body=dict(model='Qwen3-8B',messages=[dict(role='system',content=MODES[k]+' The available named relation can be queried like a SQLite table. Use it when referring to that list. Return one complete fenced sql query.'),dict(role='user',content=json.dumps(ctx))],temperature=0,top_p=1,max_tokens=640,chat_template_kwargs=dict(enable_thinking=False))
            return query(body,8017+k%2,HERE/'cache',client)[1]['sql']
        generated=[generate(k) for k in range(7)]
        result=dict(family=family,condition=cond,body=generated,majority=majority,donor=w,affected=sum(majority and s!=sigs[w] for s in sigs))
        for a in ('private','shared','gold_binding'):
            sqls=[]
            for k,s in enumerate(generated):
                old=ts[pos]['gold'] if a=='gold_binding' else anchor[w] if a=='shared' and majority and sigs[k]!=sigs[w] else anchor[k]
                sqls.append(bind(s,table,key,old))
            rep=select(db,sqls);flags=[grade(db,s,ts[-1]['gold']) for s in sqls]
            result[a]=dict(sqls=sqls,flags=flags,y=rep is not None and flags[rep],chosen=rep)
        return result
    with httpx.Client(trust_env=False,timeout=150) as client,concurrent.futures.ThreadPoolExecutor(18) as ex:
        out=list(ex.map(one,[d for d in docs if d['condition']!='explicit']))
    (HERE/'views.json').write_text(json.dumps(out))
if __name__=='__main__':main()
