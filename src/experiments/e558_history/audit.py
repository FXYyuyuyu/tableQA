from pathlib import Path
import sys,json,yaml,collections
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'e396_dev_history'))
import replay_parser as parser
ds=sys.argv[1]
runs=json.load(open(H.parent/'e394_budget_audit/audit_report.json'))['datasets'][ds]['runs'][:6]
for slot,r in enumerate(runs):
    path=Path('src/runs')/r['run']
    cfg=yaml.safe_load((path/'config.yaml').read_text())
    dif=[]
    for line in open(path/'traces.jsonl'):
        x=json.loads(line)
        sql=parser.extract(x['response'],ds,x['db_id'],cfg.get('chain_shape_fix',False))
        if (sql or '')!=(x['pred_sql'] or ''):dif.append((x['dialog_id'],x['turn_id'],sql,x['pred_sql']))
    print(ds,slot,len(dif),str(dif[:1])[:240],flush=True)
