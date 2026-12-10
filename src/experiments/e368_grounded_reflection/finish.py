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

def main():
    while True:
        gen={ds:read(H/f'status_{ds}.json') for ds in ['sparc','cosql']};ev=read(H/'evaluation_status.json')
        if ev.get('state')=='complete':break
        failed=any(x.get('state')=='failed' for x in gen.values()) or ev.get('state')=='failed';status(dict(state='failed' if failed else 'running',generation=gen,evaluation=ev))
        if failed and all(x.get('state') in ['complete','failed'] for x in gen.values()):return
        time.sleep(30)
    report=read(H/'report.json');lines=['# e368：完整三臂反思候选train结果','','这是完整冻结train选择代理，不是dev；模型自身预测历史、同库排除、硬票；EM辅助，TS/EX门不变。']
    for ds,protocols in report['datasets'].items():
        for protocol,d in protocols.items():
            table(lines,f'{ds} train {protocol} 单候选',list(d['chains'].items()));table(lines,f'{ds} train {protocol} 实际入池',[('原七链',d['baseline'])]+[(k,v['metrics']) for k,v in d['pools'].items()]);table(lines,f'{ds} train {protocol} 复制对照',[(pos+' P'+str(v['slot']),v['metrics']) for pos,values in d['copies'].items() for v in values])
    lines+=['','固定门：'+json.dumps(report['gates'],ensure_ascii=False),'','dev位置：'+str(report['dev_position'])+'。失败停止，不按单集/单链/覆盖改选位置。完整新增覆盖、oracle、错误相关、轮/段损益见report.json。']
    (H/'RESULTS_TRAIN.md').write_text('\n'.join(lines)+'\n')
    files=list(H.glob('*.py'))+[H/'report.json',H/'candidate_cache.pkl',H/'em_cache.pkl',H/'bank_manifest.json',H/'resource_review.json',H/'bank_single.jsonl',H/'bank_pool.jsonl']+[H/f'dialogs_{ds}.jsonl' for ds in ['sparc','cosql']]
    (H/'verification.json').write_text(json.dumps(dict(complete=True,files={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}),indent=2)+'\n')
    entry='\n\n## e368完整train自动验收\n\n固定门：'+json.dumps(report['gates'],ensure_ascii=False)+'；dev位置：'+str(report['dev_position'])+'。单候选、实际入池六项及复制对照见e368/RESULTS_TRAIN.md和report.json，不将train代理当dev。\n'
    p=R/'docs/EXPERIMENT_LOG.md'
    if '## e368完整train自动验收' not in p.read_text():
        with p.open('a') as f:f.write(entry)
    if report['dev_position'] is not None:
        with (H/'dev_continuation.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u',str(H/'continue_dev.py')],cwd=R,stdout=f,stderr=subprocess.STDOUT)
            while child.poll() is None:
                D=R/'src/experiments/e369_reflection_fullstack';status(dict(state='dev_running',gates=report['gates'],dev_position=report['dev_position'],generation={ds:read(D/f'status_{ds}.json') for ds in ['sparc','cosql']},evaluation=read(D/'status.json')));time.sleep(30)
            if child.returncode:status(dict(state='dev_failed',gates=report['gates']));return
    memory=Path('/home/fxy/.claude/projects/-data-fxy-workspace-text2sql-multiturn-GPT/memory')
    if memory.exists():
        (memory/'e368-auto-complete.md').write_text('# e368自动完成\n\n'+entry+'\n先读train_workflow_status.json、RESULTS_TRAIN.md、report.json及条件dev结果；没有自动部署。\n');p=memory/'MEMORY.md';s=p.read_text()
        if '[e368自动完成]' not in s:p.write_text('- [e368自动完成](e368-auto-complete.md) — 全量单候选/入池已验收，先查实际固定门与条件dev\n'+s)
    status(dict(state='complete',gates=report['gates'],dev_position=report['dev_position'],automatic_deployment=False))

if __name__=='__main__':
    try:main()
    except Exception as exc:status(dict(state='failed',error=repr(exc)));raise
