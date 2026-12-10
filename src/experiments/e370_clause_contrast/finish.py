import datetime,hashlib,json,subprocess,sys,time
from pathlib import Path
from zoneinfo import ZoneInfo
H=Path(__file__).resolve().parent;R=H.parents[2]

def read(p):
    try:return json.loads(p.read_text())
    except (OSError,json.JSONDecodeError):return {}
def status(value):
    value['updated_at']=datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat();p=H/'train_workflow.tmp';p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');p.replace(H/'train_workflow_status.json')
def table(lines,title,rows):
    lines.extend(['','## '+title,'','| 方式 | QM-EM | QM-TS | QM-EX | IM-EM | IM-TS | IM-EX |','|---|---:|---:|---:|---:|---:|---:|'])
    for name,m in rows:lines.append('| '+name+' | '+' | '.join(f'{m[k][j]:.4f}' for j in ['qm','im'] for k in ['em','ts','ex'])+' |')

def publish_train(report):
    """Replace stale entrypoints only after complete labels and both datasets."""
    assert set(report['datasets'])=={'sparc','cosql'}
    cost={'generation':{ds:read(H/f'status_{ds}.json') for ds in ['sparc','cosql']}}
    assert all(v.get('state')=='complete' for v in cost['generation'].values())
    evaluation=read(H/'evaluation_status.json')
    assert evaluation.get('state')=='complete' and evaluation.get('unknowns')==0
    events=[]
    for line in (H/'stream_requests.jsonl').read_text().splitlines():
        try:events.append(json.loads(line))
        except json.JSONDecodeError:continue
    complete=[x for x in events if x.get('state')=='complete']
    cost.update(completed_http_requests=len(complete),failed_http_requests=sum(x.get('state')=='failed' for x in events),prompt_tokens=sum((x.get('usage') or {}).get('prompt_tokens',0) for x in complete),completion_tokens=sum((x.get('usage') or {}).get('completion_tokens',0) for x in complete),offline_resource_cost_included=False,offline_resource_logs='e367/e368 stream_requests.jsonl, separately retained')
    (H/'generation_cost.json').write_text(json.dumps(cost,ensure_ascii=False,indent=2)+'\n')
    lines=['# e370：完整四臂train已验收','','完整冻结train选择代理，不是dev；两数据集方法一致，无单链准确率准入门。单候选、实际入池六项和复制对照见 [RESULTS_TRAIN.md](RESULTS_TRAIN.md)；逐项门、覆盖、相关性和轮段损益见 [report.json](report.json)。']
    for ds,p in report['datasets'].items():
        d=p['normal'];table(lines,ds+' train 实际入池',[('原七链',d['baseline'])]+[(k,v['metrics']) for k,v in d['pools'].items()])
    lines+=['','固定双train门：'+json.dumps(report['gates'],ensure_ascii=False),'','条件dev位置：'+str(report['dev_position'])+'。不自动部署。运行/条件dev结局看 [train_workflow_status.json](train_workflow_status.json)。没有完整dev证据不能声称超越e358或SOTA。','','[预注册](PREREG.md)、[输入审计](input_audit.json)、[来源审阅](resource_review.json)、[调用成本](generation_cost.json)。e367/e368原原因库门未过；此处是18个助手已核来源的SQL/语法对照，不是原反思门通过。']
    (H/'README.md').write_text('\n'.join(lines)+'\n')
    note='> **e370完整train自动验收（2026-11-10方案）**：固定门 '+json.dumps(report['gates'],ensure_ascii=False)+'；条件dev位置 '+str(report['dev_position'])+'。完整单候选/实际入池六项见 `src/experiments/e370_clause_contrast/RESULTS_TRAIN.md`；当前条件dev结局以 `train_workflow_status.json` 为准。没有自动部署，train不冒充dev或SOTA。\n'
    for name in ['STATUS_AND_PLAN.md','PROJECT_SUMMARY.md','RESEARCH_LEDGER.md','NEXT_PROPOSALS.md','BEST_RESULTS.md']:
        path=R/'docs'/name;s=path.read_text()
        if '**e370完整train自动验收' not in s:
            i=s.find('\n');path.write_text(s[:i+1]+'\n'+note+s[i+1:])
    for name,key in [('e340_error_targeted/resources_status.json','latest_review'),('e350_normalized_history/workflow_status.json','latest_followup')]:
        path=R/'src/experiments'/name;x=read(path);x[key]=dict(experiment='e370_clause_contrast',state='train_complete',gates=report['gates'],dev_position=report['dev_position'],status_path='src/experiments/e370_clause_contrast/train_workflow_status.json',review='src/experiments/e370_clause_contrast/RESULTS_TRAIN.md',frozen_candidate_pool_changed=False);path.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')

def main():
    while True:
        gen={ds:read(H/f'status_{ds}.json') for ds in ['sparc','cosql']};ev=read(H/'evaluation_status.json')
        if ev.get('state')=='complete':break
        failed=any(x.get('state')=='failed' for x in gen.values()) or ev.get('state')=='failed';status(dict(state='failed' if failed else 'running',generation=gen,evaluation=ev))
        if failed and all(x.get('state') in ['complete','failed'] for x in gen.values()):return
        time.sleep(30)
    report=read(H/'report.json');lines=['# e370：完整四臂SQL对照候选train结果','','这是完整冻结train选择代理，不是dev；模型自身预测历史、同库排除、硬票；EM辅助，TS/EX门不变。']
    for ds,protocols in report['datasets'].items():
        for protocol,d in protocols.items():
            table(lines,f'{ds} train {protocol} 单候选',list(d['chains'].items()));table(lines,f'{ds} train {protocol} 实际入池',[('原七链',d['baseline'])]+[(k,v['metrics']) for k,v in d['pools'].items()]);table(lines,f'{ds} train {protocol} 复制对照',[(pos+' P'+str(v['slot']),v['metrics']) for pos,values in d['copies'].items() for v in values])
    lines+=['','固定门：'+json.dumps(report['gates'],ensure_ascii=False),'','dev位置：'+str(report['dev_position'])+'。失败停止，不按单集/单链/覆盖改选位置。完整新增覆盖、oracle、错误相关、轮/段损益见report.json。']
    (H/'RESULTS_TRAIN.md').write_text('\n'.join(lines)+'\n')
    publish_train(report)
    files=list(H.glob('*.py'))+[H/'report.json',H/'candidate_cache.pkl',H/'em_cache.pkl',H/'bank_manifest.json',H/'resource_review.json',H/'bank_single.jsonl',H/'bank_pool.jsonl']+[H/f'dialogs_{ds}.jsonl' for ds in ['sparc','cosql']]
    (H/'verification.json').write_text(json.dumps(dict(complete=True,files={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}),indent=2)+'\n')
    entry='\n\n## e370完整train自动验收\n\n固定门：'+json.dumps(report['gates'],ensure_ascii=False)+'；dev位置：'+str(report['dev_position'])+'。单候选、实际入池六项及复制对照见e370/RESULTS_TRAIN.md和report.json，不将train代理当dev。\n'
    p=R/'docs/EXPERIMENT_LOG.md'
    if '## e370完整train自动验收' not in p.read_text():
        s=p.read_text();i=s.find('\n');p.write_text(s[:i+1]+entry+'\n'+s[i+1:])
    if report['dev_position'] is not None:
        with (H/'dev_continuation.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u',str(H/'continue_dev.py')],cwd=R,stdout=f,stderr=subprocess.STDOUT)
            while child.poll() is None:
                D=R/'src/experiments/e371_clause_contrast_fullstack';status(dict(state='dev_running',gates=report['gates'],dev_position=report['dev_position'],generation={ds:read(D/f'status_{ds}.json') for ds in ['sparc','cosql']},evaluation=read(D/'status.json')));time.sleep(30)
            if child.returncode:status(dict(state='dev_failed',gates=report['gates']));return
    memory=Path('/home/fxy/.claude/projects/-data-fxy-workspace-text2sql-multiturn-GPT/memory')
    if memory.exists():
        (memory/'e370-auto-complete.md').write_text('# e370自动完成\n\n'+entry+'\n先读train_workflow_status.json、RESULTS_TRAIN.md、report.json及条件dev结果；没有自动部署。\n');p=memory/'MEMORY.md';s=p.read_text()
        if '[e370自动完成]' not in s:p.write_text('- [e370自动完成](e370-auto-complete.md) — 全量单候选/入池已验收，先查实际固定门与条件dev\n'+s)
    status(dict(state='complete',gates=report['gates'],dev_position=report['dev_position'],automatic_deployment=False))

if __name__=='__main__':
    try:main()
    except Exception as exc:status(dict(state='failed',error=repr(exc)));raise
