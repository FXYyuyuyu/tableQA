#!/usr/bin/env python3
"""Live status, complete report, and preauthorized conditional dev continuation."""
import datetime,hashlib,json,os,pickle,re,subprocess,sys,time,urllib.request
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo
H=Path(__file__).resolve().parent;R=H.parents[2]

def read(path):
    try:return json.loads(path.read_text())
    except (OSError,json.JSONDecodeError):return {}
def write(value):
    value['updated_at']=datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    try:value['stream_transport']=json.loads((H/'stream_requests.jsonl').read_text().splitlines()[-1])
    except (OSError,IndexError,json.JSONDecodeError):pass
    p=H/'workflow_status.tmp';p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');p.replace(H/'workflow_status.json')
def servers():
    result={};opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for port in (8017,8018):
        try:
            with opener.open(f'http://127.0.0.1:{port}/metrics',timeout=2) as f:s=f.read().decode()
            values={}
            for key in ['num_requests_running','num_requests_waiting']:
                values[key]=sum(float(x) for x in re.findall(r'^vllm:'+key+r'(?:\{[^\n]*\})?\s+([0-9.eE+-]+)',s,re.M))
            result[str(port)]=dict(healthy=True,**values)
        except Exception as exc:result[str(port)]=dict(healthy=False,error=repr(exc))
    return result

def augment(report):
    """Complete-only diagnostics; never changes the frozen acceptance gate."""
    sys.path.insert(0,str(R/'src/experiments/e362_where_provenance'))
    from rule import features
    with (H/'candidate_cache.pkl').open('rb') as f:cache=pickle.load(f)
    audits={}
    for ds,protocols in report['datasets'].items():
        with (R/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl').open('rb') as f:a=pickle.load(f)
        trace={(str(d['did']),int(t['tid'])):t for d in map(json.loads,(H/f'dialogs_{ds}.jsonl').read_text().splitlines()) for t in d['turns']}
        audits[ds]={}
        for mode in ['control','semantic']:
            counts=Counter()
            for t in a['turns']:
                arm=trace[(str(t['did']),int(t['tid']))]['arms'][mode];pair=arm['tracks'];counts['model_turns']+=1;counts['direct_fallbacks']+=arm['direct_fallback']
                for track,x in pair.items():
                    counts['invalid_proposals']+=not bool(x['sql']);counts['fk_bound_proposals']+=bool(x['binding_proofs']);counts['unspecified_parent']+=x['parent']=='UNSPECIFIED'
                    if int(t['tid'])>0:counts['parent_switches']+=x['parent'] in ['A','B'] and x['parent']!=track
                if not pair['A']['sql'] or not pair['B']['sql']:
                    counts['pair_has_invalid']+=1;continue
                fa,fb=(features(pair[track]['sql'],t['db']) for track in ['A','B'])
                if not(fa['safe'] and fb['safe']):counts['pair_structure_unresolved']+=1;continue
                if fa['fingerprint']==fb['fingerprint']:counts['same_supported_structure']+=1
                elif fa['root_type']!=fb['root_type'] or len(fa['scopes'])!=len(fb['scopes']) or any(fa['scopes'][0][k]!=fb['scopes'][0][k] for k in ['tables','inner_fk_edges','conditions','group','having','order','limit','offset']):counts['different_relational_scope']+=1
                else:counts['projection_or_distinct_or_nested_difference']+=1
            audits[ds][mode]=dict(counts)
        for protocol,entry in protocols.items():
            label_key='extended' if protocol=='extended' else 'normal'
            for name,metrics in entry['chains'].items():
                mode,track=name.rsplit('_',1);depth=defaultdict(list)
                for t in a['turns']:
                    x=trace[(str(t['did']),int(t['tid']))]['arms'][mode]['tracks'][track]
                    p=cache[(ds,x['sql'],t['gold'],t['db'])]['value'];label=p['labels'][p['sql']][label_key]
                    depth[int(t['tid'])].append(label)
                metrics['by_depth']={str(k):dict(n=len(v),qm_ts=100*sum(x['ts'] for x in v)/len(v),qm_ex=100*sum(x['ex'] for x in v)/len(v)) for k,v in depth.items()}
                first=depth[0];follow=[x for k,v in depth.items() if k>0 for x in v]
                metrics['first_qm_ts']=100*sum(x['ts'] for x in first)/len(first)
                metrics['followup_qm_ts']=100*sum(x['ts'] for x in follow)/len(follow)
    report['proposal_and_parent_audit']=audits
    (H/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    return report

def publish(report):
    text='# e364：双解释状态生成与固定位置入池\n\n完整双train已完成。所有新指标为选择代理，不冒充正式dev；两集同配置，控制/semantic各A/B两状态，非法SQL不投票。详见PREREG。\n\n'
    for ds,protocols in report['datasets'].items():
        text+='## '+ds+'\n\n'
        for protocol,d in protocols.items():
            text+='### '+protocol+'\n\n| 单候选 | QM-TS | IM-TS | QM-EX | IM-EX | 错误phi | 同错条件同答% | 新覆盖轮 |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
            for mode,m in d['chains'].items():
                values=[m['ts']['qm'],m['ts']['im'],m['ex']['qm'],m['ex']['im'],m['mean_error_phi'],m['mean_wrong_same_given_both_wrong_pct'],m['new_covered_turns']]
                text+='| '+mode+' | '+' | '.join(f'{v:.4f}' for v in values)+' |\n'
            text+='\n| 双候选入池 | QM-TS | IM-TS | ΔQM-TS | ΔIM-TS | QM-EX | IM-EX | 轮赢/输 | 段赢/输 |\n|---|---:|---:|---:|---:|---:|---:|---|---|\n'
            for mode,p in d['pools'].items():
                m=p['metrics'];c=p['ts_changes'];values=[m['ts']['qm'],m['ts']['im'],m['ts']['delta_qm'],m['ts']['delta_im'],m['ex']['qm'],m['ex']['im']]
                text+='| '+mode+' | '+' | '.join(f'{v:.4f}' for v in values)+f" | {c['turn_wins']}/{c['turn_losses']} | {c['dialogue_wins']}/{c['dialogue_losses']} |\n"
            text+='\n单独A/B作第八链的诊断、复制对照与完整对话oracle均在report.json；不得从诊断另挑入池位置。\n\n'
            if 'em' in d['baseline']:
                text+='原七链基线六项（QM-EM/QM-TS/QM-EX；IM-EM/IM-TS/IM-EX）：'+str([d['baseline'][m][k] for k in ['qm','im'] for m in ['em','ts','ex']])+'。\n\n'
                text+='| 辅助EM（train，同一准备SQL） | QM-EM | IM-EM |\n|---|---:|---:|\n'
                for name,item in d['chains'].items():text+=f"| 单候选 {name} | {item['em']['qm']:.4f} | {item['em']['im']:.4f} |\n"
                for name,item in d['pools'].items():text+=f"| 入池 {name} | {item['metrics']['em']['qm']:.4f} | {item['metrics']['em']['im']:.4f} |\n"
                text+='\n'
    text+='## 固定门\n\n'+json.dumps(report['gates'],ensure_ascii=False)+'\n\n预定dev位置：'+str(report['dev_position'])+'。不通过则停止；通过仅按该位置自动继续完整dev，不把train/覆盖当正式系统成绩。没有软加权。\n'
    costs={}
    for ds in ['sparc','cosql']:
        cost={}
        for row in map(json.loads,(H/f'dialogs_{ds}.jsonl').read_text().splitlines()):
            for k,v in row['request_counts'].items():cost[k]=cost.get(k,0)+v
        costs[ds]=cost
    text+='\n完成轨迹调用计数：'+json.dumps(costs)+'。失败后被丢弃的未完成对话请求不一定全部计入，不能作为整个实验总成本。\n'
    text+='\nA/B是同次调用的输出轨，允许父轨切换，不宣称两条统计独立链。提案结构/父状态执行率、首轮/追问和深度统计见report.json；不同SQL不能直接当作有效语义多样性。资源沿用e340清洗库再隔离已审问题条目，本轮没有逐条人工重审整个库。\n'
    (H/'README.md').write_text(text)
    paths=list(H.glob('*.py'))+[H/'PREREG.md',H/'preparation.json',H/'bank_reviewed.jsonl',H/'demo_drop_union.json',H/'report.json',H/'candidate_cache.pkl',R/'src/mtsql/gen/sql_guard.py']
    if (H/'em_cache.pkl').exists():paths.append(H/'em_cache.pkl')
    paths += [R/f'data/{ds}/train.json' for ds in ['sparc','cosql']]
    paths += [H/f'{stem}_{ds}{ext}' for ds in ['sparc','cosql'] for stem,ext in [('cfg','.yaml'),('dialogs','.jsonl')]]
    (H/'verification.json').write_text(json.dumps(dict(complete=True,request_counts=costs,files={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}),indent=2)+'\n')
    entry='\n\n## e364 自动完成记录\n\n完整双train已完成；固定门：'+json.dumps(report['gates'],ensure_ascii=False)+'；dev位置：'+str(report['dev_position'])+'。单候选、固定入池、复制对照和覆盖详见src/experiments/e364_semantic_beam/README.md及report.json，不将train当dev。\n'
    p=R/'docs/EXPERIMENT_LOG.md'
    if '## e364 自动完成记录' not in p.read_text():
        with p.open('a') as f:f.write(entry)

def record_completion(report):
    memory=Path('/home/fxy/.claude/projects/-data-fxy-workspace-text2sql-multiturn-GPT/memory')
    if memory.is_dir():
        text='# e364自动完成（不自动部署）\n\n完整train固定门：'+json.dumps(report['gates'],ensure_ascii=False)+'；dev位置：'+str(report['dev_position'])+'。先读src/experiments/e364_semantic_beam/README.md、report.json和workflow_status.json。\n'
        D=R/'src/experiments/e366_semantic_fullstack';dev=read(D/'report.json')
        if dev:text+='\n条件dev已完成，主门：'+json.dumps(dev.get('primary_ts_ex_vs_e358_and_control'),ensure_ascii=False)+'。单候选与完整入池在e366/README.md，不能按数据集拼接或因EM单项切换。\n'
        (memory/'e364-auto-complete.md').write_text(text)
        p=memory/'MEMORY.md';s=p.read_text()
        if '[e364自动完成]' not in s:p.write_text('- [e364自动完成](e364-auto-complete.md) — 固定train/条件dev已结束，先读完整单候选与入池；未自动部署\n'+s)

def main():
    while True:
        generation={ds:read(H/f'status_{ds}.json') for ds in ['sparc','cosql']};ev=read(H/'evaluation_status.json')
        state='running'
        if any(x.get('state')=='failed' for x in generation.values()) or ev.get('state')=='failed':state='failed'
        if ev.get('state')=='complete':break
        write(dict(state=state,generation=generation,evaluation=ev,services=servers()))
        # Keep the summary fresh while an unaffected generator is still running.
        if state=='failed' and all(x.get('state') in ['complete','failed'] for x in generation.values()):return
        time.sleep(30)
    report=read(H/'report.json')
    if not report.get('auxiliary_em',{}).get('complete'):
        write(dict(state='supplementing_auxiliary_em',train_gates=report['gates'],note='Primary TS/EX complete; computing EM for all arms without changing gates'))
        from supplement_em import supplement
        report=supplement(report,progress=write)
    report=augment(report);publish(report)
    if report['dev_position'] is not None:
        log=(H/'dev_continuation.log').open('a');p=subprocess.Popen([sys.executable,'-u',str(H/'continue_dev.py')],cwd=R,stdout=log,stderr=subprocess.STDOUT)
        while p.poll() is None:
            D=R/'src/experiments/e366_semantic_fullstack'
            write(dict(state='dev_running',train_gates=report['gates'],dev_position=report['dev_position'],dev_generation={ds:read(D/f'status_{ds}.json') for ds in ['sparc','cosql']},dev_evaluation=read(D/'status.json'),services=servers()));time.sleep(30)
        if p.returncode:write(dict(state='dev_failed',train_gates=report['gates'],note='Read dev_continuation.log; no complete dev claim'));return
    record_completion(report)
    write(dict(state='complete',train_gates=report['gates'],dev_position=report['dev_position'],note='Read full train README/report and conditional dev report; no automatic deployment'))

if __name__=='__main__':
    try:main()
    except Exception as exc:write(dict(state='summary_failed',error=repr(exc)));raise
