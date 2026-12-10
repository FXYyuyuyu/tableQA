"""Read one utterance per line from stdin and emit predictions for one dialogue."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def predict(dataset,db,questions,mode,transform=None):
    from generate_memory import gen,legacy_generator
    from list_state import update
    transform=transform or update
    meta=next((m for m in gen.read(gen.ROOT/'data'/dataset/'tables.json') if m['db_id']==db),None)
    if meta is None:
        raise ValueError(f'Unknown database {db} in {dataset}')
    fields=defaultdict(list)
    for i,c in meta['column_names_original']:
        if i>=0:
            fields[meta['table_names_original'][i].lower()].append(c)
    database=gen.ROOT/'data'/dataset/'database'/db/(db+'.sqlite')
    header='SQLite schema:\n'+legacy_generator.schema(dataset,db)[0]+'\nForeign keys: '+legacy_generator.layout(meta)+'\n'
    history=[]
    memory=None
    state=gen.DialogueState('online',db)
    with TemporaryDirectory(prefix='rowset-dialogue-') as temp:
        folder=Path(temp)
        (folder/'requests').mkdir()
        (folder/'answers').mkdir()
        if mode=='p3':
            cfg=gen.RunConfig.from_yaml(str(gen.ROOT/'src/runs'/gen.RUNS[dataset]/'config.yaml'))
            prompter=gen.make_prompter(cfg)
            tok=gen.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
            client=gen.P3Client(tok,8017,lambda *args:gen.request(*args,folder=folder))
        else:
            legacy_generator.OUT=folder
        for line in questions:
            q=line.strip()
            if not q:
                continue
            j=len(history)
            last=state.commits[-1].pred_sql if j else ''
            if mode=='p3':
                reply=gen.edit(cfg,client,prompter,state,db,q,None)
                raw=gen.snap_literals(gen.structured_postprocess(reply,str(database)),gen.build_value_map(str(database)))
            else:
                body=header
                if j:
                    body+=legacy_generator.transcript(history)+'\nPredicted SQL for preceding question:\n'+(last or '(unavailable)')+'\n'
                body+=f'User {j+1}: '+q
                name=f'online-{j}'
                legacy_generator.generate((name,legacy_generator.PLAIN,body))
                raw=gen.read(folder/'answers'/(name+'.json'))['sql']
            sql,reason,memory,anchor=transform(q,raw,last,memory,j,fields,database,True)
            state.commit(j,q,sql,sql)
            history.append(q)
            yield dict(turn=j+1,question=q,sql=sql,operation=reason,source_turn=None if anchor is None else anchor+1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=('sparc','cosql'),required=True)
    parser.add_argument('--db',required=True)
    parser.add_argument('--generator',choices=('plain','p3'),default='plain')
    args=parser.parse_args()
    for prediction in predict(args.dataset,args.db,sys.stdin,args.generator):
        print(json.dumps(prediction,ensure_ascii=False),flush=True)
