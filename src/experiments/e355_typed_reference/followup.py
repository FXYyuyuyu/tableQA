#!/usr/bin/env python3
import ast,atexit,datetime,json,os,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];os.chdir(R)
P=H/'pipeline_status.json';P.write_text(json.dumps(dict(state='waiting_train'),indent=2)+'\n')
def exit_status():
    current=json.loads(P.read_text())
    if current.get('state') not in ['complete','failed']:
        current.update(state='failed',reason='Followup exited unexpectedly; see followup.log');P.write_text(json.dumps(current,indent=2)+'\n')
atexit.register(exit_status)
while True:
    try:status=json.loads((H/'status.json').read_text())
    except (OSError,json.JSONDecodeError):status={}
    if status.get('state')=='complete':break
    if status.get('state')=='failed':
        P.write_text(json.dumps(dict(state='failed',reason='train engine failed',details=status),indent=2)+'\n');sys.exit(1)
    time.sleep(10)
r=json.loads((H/'report.json').read_text());gate=r['train_gate']['repair'];dev=R/'src/experiments/e356_typed_fullstack'
if gate:
    P.write_text(json.dumps(dict(state='dev_running'),indent=2)+'\n')
    env=dict(os.environ,PYTHONPATH='src:.',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with (dev/'run.log').open('w') as f:subprocess.run([sys.executable,str(dev/'run.py')],stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
    with (dev/'analysis.log').open('w') as f:subprocess.run([sys.executable,str(R/'src/experiments/e345_dev_fullstack/analyze.py'),str(dev)],stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
    with (dev/'scope_audit.log').open('w') as f:subprocess.run([sys.executable,str(dev/'scope_audit.py')],stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
    rep=json.loads((dev/'report.json').read_text())
    keys=['QM-EM','QM-TS','QM-EX','IM-EM','IM-TS','IM-EX']
    text='# e356：统一有状态候选修复完整 dev\n\n自动完整验收，固定两集同一规则；历史不变，冻结七链比较基线与官方函数不变。训练依据/门见e355，事前定义见PREREG.md。\n\n| 数据/方式 | '+' | '.join(keys)+' |\n|---|'+'---:|'*6+'\n'
    for ds,arms in rep['datasets'].items():
        for arm,x in arms.items():
            text+='| '+ds+'/'+arm+' | '+' | '.join('{:.4f}'.format(x['metrics'][k]) for k in keys)+' |\n'
    text+='\n统一六项验收：'+str(rep['strict_improvement'])+'。点估计不能外推显著SOTA；逐轮/段/按库损益见report.json和flags，提交见pred_*.sql。\n'
    (dev/'README.md').write_text(text)
else:
    (dev/'status.json').write_text(json.dumps(dict(state='skipped',reason='e355 frozen train gate failed'),indent=2)+'\n')
    (dev/'README.md').write_text('# e356：未运行\n\ne355原冻结双train门未过，按PREREG停止；没有新dev成绩。\n')
P.write_text(json.dumps(dict(state='complete',train_gate=gate,dev_ran=gate,completed_at=datetime.datetime.now().isoformat()),indent=2)+'\n')
