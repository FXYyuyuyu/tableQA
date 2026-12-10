#!/usr/bin/env python3
"""Reproduce the deployed stack, then evaluate two frozen preprocessing arms."""
import copy
import hashlib
import importlib.util
import json
import os
import pickle
import resource
import signal
import sqlite3
import sys
import time
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

HERE=Path(os.environ.get('EXPERIMENT_OUT',str(Path(__file__).resolve().parent))).resolve()
HERE.mkdir(parents=True,exist_ok=True)
ROOT=HERE.parents[2]
os.chdir(ROOT)
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',UGROUND='1',IXPREF='1',NOJ2='1',NOR4PREF='1',UNCAST='1',R2_PREC='1')
sys.path[:0]=[str(ROOT/'src'),str(ROOT),str(ROOT/'src/experiments/e273_select_train'),str(ROOT/'src/experiments/e149_oracle_anatomy'),str(ROOT/'src/experiments/e278_train_testsuite'),str(ROOT/'src/experiments/e325_cosql_errors')]
FLAGS='W4 W5 W5B W6 W7 W9 W11 W12 W15 W13'.split()
os.environ.update({f:'1' for f in FLAGS})
MODES=os.environ.get('EXPERIMENT_MODES','baseline,signature,candidate,repair_coverage').split(',')


def apply_binary(table,ds,layer):
    sys.path.insert(0,str(ROOT/'src/experiments/e347_binary_set'))
    from propose import structural,prove
    histories=defaultdict(list);proofs=[]
    for i,t in enumerate(table):
        did=str(t['did']);histories[did].append(t['q']);context=' '.join(histories[did])
        allsql=[c['sql'] for c in t['cands'] if c['sql']]
        for c in t['cands']:
            p=structural(c['sql'],t['db'],context)
            if p:p=prove(c['sql'],p,t['db'],i,allsql)
            if not p:continue
            proofs.append(dict(dataset=ds,layer=layer,index=i,did=did,tid=t['tid'],slot=c['slot'],db=t['db'],q=t['q'],
                               before=c['sql'],after=p['sql'],evidence=p['proof']))
            c['sql']=p['sql'];c['raw']=p['sql']
    return table,proofs


def formal_candidates(ds,meta,S):
    """Reproduce the legacy core's channel inputs and old-pool-only R4 map."""
    path='src/experiments/e081_contrastive/cache.jsonl' if ds=='sparc' else 'src/experiments/e220_cosql/cache_cosql.jsonl'
    initial=list(map(json.loads,(ROOT/path).read_text().splitlines()))
    if [(str(r['dialog_id']),r['turn_id']) for r in initial]!=[(t['did'],t['tid']) for t in meta]:raise RuntimeError('core source identity mismatch')
    sqls={(c['sql'],r['db_id']) for r in initial for c in r['cands'] if c['sql']}
    if ds=='sparc':
        for r in map(json.loads,(ROOT/'src/runs/e097_routed/traces.jsonl').read_text().splitlines()):
            sqls.add((S.rep(r['pred_sql'],r['db_id']),r['db_id']))
    r4={}
    for sql,db in sorted(sqls):
        new,hit=S.E4.r4_repair(sql,db)
        if hit:r4[(sql,db)]=new
    from uncast import uncast
    channel_path='src/experiments/e268_value_audit/chan_eval_r2p.json' if ds=='sparc' else 'src/experiments/e316_paper_runs/chan_eval_cosql_r2p.json'
    channel=json.loads((ROOT/channel_path).read_text())
    runs=('e316r_e215d_e055fp_lessonfirst e318d_plan1 e316r_e139_edit e316r_e224d_e170_fix e316r_e139_e005 e313d_p5 e316r_e142_chainrw_bankv2' if ds=='sparc' else 'e316c_e055fp_lesson e318c_plan1 e316c_edit e316c_e170fix e316c_e005 e318c_a7ng e316c_chainrw').split()
    rows=copy.deepcopy(meta)
    for i,t in enumerate(rows):
        t['cands']=[]
        for slot,run in enumerate(runs):
            raw=channel[run]['sql'].get(str(i),'') or '';key=(raw,t['db'])
            t['cands'].append(dict(slot=slot,raw=raw,sql=uncast(r4.get(key,raw)),r4=key in r4,ok=False))
    return rows


def init_worker():
    vms=int(next(l.split()[1] for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmSize:')))*1024
    resource.setrlimit(resource.RLIMIT_AS,(vms+1024**3,vms+1024**3))


def readonly_cursor(path):
    global UNKNOWN
    con=sqlite3.connect(f'file:{path}?mode=ro',uri=True)
    con.text_factory=lambda b:b.decode(errors='ignore')
    start=time.monotonic()
    def progress():
        global UNKNOWN
        if time.monotonic()-start>10:UNKNOWN='SQLite execution timeout';return 1
        return 0
    con.set_progress_handler(progress,10000)
    return con.cursor()


def pool_job(job):
    kind,arg=job
    global UNKNOWN
    UNKNOWN=None
    def expired(*_):
        global UNKNOWN
        UNKNOWN='hard task timeout';raise TimeoutError(UNKNOWN)
    signal.signal(signal.SIGALRM,expired);signal.alarm(180)
    try:
        if kind=='execute':
            sql,db=arg;cur=readonly_cursor(ROOT/'data/sparc/database'/db/f'{db}.sqlite')
            try:
                cur.execute(sql);cols=[c[0].lower() for c in cur.description]
                rows=[tuple('' if v is None else str(v) for v in r) for r in cur.fetchmany(20000)]
                result=dict(sig=(tuple(sorted(rows)),len(cols)) if rows else ((),tuple(cols)),cols=tuple(cols),n=len(rows),ncol=len(cols))
            except sqlite3.Error:result=None
            finally:cur.close();cur.connection.close()
        elif kind=='robust':
            key,qi,db,sqls,allsql=arg
            import gen as G
            from eval.exec_eval import remove_distinct,postprocess
            lits=G.sql_literals(allsql);cons=[];out={s:[] for s in sqls}
            try:
                for k in range(8):
                    try:con=G.build(db,lits,f'infer-{qi}-{k}')
                    except (KeyError,sqlite3.Error):continue # Matches the existing SUB.work construction policy.
                    cons.append(con)
                    for sql in sqls:
                        start=time.monotonic()
                        con.set_progress_handler(lambda:int(time.monotonic()-start>5),10000)
                        try:
                            rows=con.execute(remove_distinct(postprocess(sql))).fetchmany(200001)
                            if len(rows)>200000:raise MemoryError('probe row budget exceeded; unknown')
                            out[sql].append(tuple(sorted(tuple(sorted(map(repr,r))) for r in rows)))
                        except sqlite3.Error as exc:
                            if 'interrupt' in str(exc).lower():raise TimeoutError('probe execution timeout')
                            out[sql].append(None)
                result={s:tuple(v) for s,v in out.items()}
            finally:
                for con in cons:con.close()
        elif kind=='pair':
            import anatomy as A
            from eval.evaluation import Evaluator
            a,b,db=arg
            try:result=bool(Evaluator().eval_exact_match(A.parsed(a,db),A.parsed(b,db)))
            except (AssertionError,KeyError,ValueError,IndexError,TypeError):result=False
        elif kind=='label':
            ds,sql,gold,db=arg
            import anatomy as A
            import eval.exec_eval as EE
            from eval.evaluation import Evaluator
            EE.get_cursor_from_path=readonly_cursor
            try:em=bool(Evaluator().eval_exact_match(A.parsed(sql,db),A.parsed(gold,db)))
            except (AssertionError,KeyError,ValueError,IndexError,TypeError):em=False
            values={}
            for key,base in [('ts',ROOT/'data/sparc/database-testsuite'),('ex',ROOT/'data'/ds/'database')]:
                values[key]=bool(EE.eval_exec_match(str(base/db/f'{db}.sqlite'),sql,gold,False,False,False))
                if UNKNOWN:raise TimeoutError(UNKNOWN)
            result=dict(em=em,**values)
        else:raise ValueError(kind)
        if UNKNOWN:raise TimeoutError(UNKNOWN)
        return job,dict(value=result,error=None)
    except Exception as exc:return job,dict(value=None,error=f'{type(exc).__name__}: {exc}')
    finally:signal.alarm(0)


def load_predictions(path,rows):
    lines=Path(path).read_text().splitlines();result=[];at=0;prev=None
    for t in rows:
        if prev is not None and t['did']!=prev:
            if at>=len(lines) or lines[at].strip():raise RuntimeError(f'{path}: bad dialogue boundary')
            at+=1
        result.append(lines[at]);at+=1;prev=t['did']
    if any(l.strip() for l in lines[at:]):raise RuntimeError('extra prediction rows')
    return result


def write_predictions(path,rows,sqls):
    parts=[];prev=None
    for t,s in zip(rows,sqls):
        if prev is not None and prev!=t['did']:parts.append('')
        parts.append(s);prev=t['did']
    Path(path).write_text('\n'.join(parts)+'\n')


def main():
    import sel as S
    from eval.exec_eval import remove_distinct,postprocess
    from mtsql.data.loader import load_dialogues
    import gen as G
    status=dict(state='preparing')
    def save():
        status['updated_at']=time.strftime('%Y-%m-%d %H:%M:%S')
        p=HERE/'status.tmp';p.write_text(json.dumps(status,indent=2));p.replace(HERE/'status.json')
    save()
    @lru_cache(None)
    def normal(s):return remove_distinct(postprocess(s)) if s else s
    data={};jobs=set()
    for ds,tag in [('sparc','s'),('cosql','c')]:
        rows=json.loads((ROOT/f'src/experiments/e273_select_train/cache_dev_e335ng_{tag}.json').read_text())
        for t in rows:t['cands']=t['cands'][:7];t['route']=None
        S.set_ctx(rows)
        dev=load_dialogues(ds,'dev')
        for t in rows:
            gold=dev[int(t['did'])]['interaction'][int(t['tid'])]['query']
            if ' '.join(gold.strip('\t ;').split())!=' '.join(t['gold'].strip('\t ;').split()):raise RuntimeError('gold identity mismatch')
            t['gold']=' '.join(gold.strip('\t ;').split())
        prefix=ROOT/f'src/experiments/e334_witness_chain/pred_e335ng_{tag}'
        saved={k:load_predictions(str(prefix)+f'_{k}.sql',rows) for k in ['S','X','em']}
        formal=formal_candidates(ds,rows,S)
        data[ds]=dict(rows=rows,formal=formal,saved=saved,tag=tag)
        tables=[rows,formal]
        if 'binary_signature' in MODES:
            proxy,pp=apply_binary(copy.deepcopy(rows),ds,'representative')
            core,cp=apply_binary(copy.deepcopy(formal),ds,'core')
            data[ds].update(binary_proxy=proxy,binary_core=core,binary_proofs=pp+cp)
            tables.extend([proxy,core])
        for table in tables:
            for t in table:
                for c in t['cands']:
                    if c['sql']:jobs.add(('execute',(c['sql'],t['db'])));jobs.add(('execute',(normal(c['sql']),t['db'])))
    cache_path=HERE/'work_cache.pkl'
    work=pickle.loads(cache_path.read_bytes()) if cache_path.exists() else {}
    with ProcessPoolExecutor(8,initializer=init_worker) as pool:
        def run_jobs(jobs,stage):
            nonlocal work
            missing=sorted(set(jobs)-work.keys(),key=repr)
            status.update(state=stage,stage_total=len(missing),stage_done=0);save()
            for n,(job,res) in enumerate(pool.map(pool_job,missing,chunksize=1),1):
                if res['error']:
                    work[job]=res;cache_path.write_bytes(pickle.dumps(work));raise RuntimeError(f'{stage}: {res["error"]}; {repr(job)[:250]}')
                work[job]=res
                if n%50==0:status['stage_done']=n;save()
            cache_path.write_bytes(pickle.dumps(work));status['stage_done']=len(missing);save()
        run_jobs(jobs,'executing_candidates')
        def raw_exq(s,db):return work.get(('execute',(s,db)),{}).get('value')
        def sig_exq(s,db):return raw_exq(normal(s),db) if raw_exq(s,db) is not None else None
        old_exq=S.exq
        robust_jobs=set();plans={};affected={}
        for ds,d in data.items():
            rows=d['rows'];plans[ds]={}
            for mode in MODES:
                table=copy.deepcopy(rows)
                core=copy.deepcopy(rows if mode=='repair_coverage' else d['formal'])
                if mode=='binary_signature':
                    table=copy.deepcopy(d['binary_proxy']);core=copy.deepcopy(d['binary_core'])
                if mode=='candidate':
                    for tt in [table,core]:
                        for t in tt:
                            for c in t['cands']:c['sql']=normal(c['sql']);c['raw']=normal(c['raw'])
                S.set_ctx(table);S.exq=sig_exq if mode in ['signature','binary_signature'] else raw_exq
                S.set_ctx(core)
                # Candidate mode is normalized; execute lookup already includes it.
                plan=[]
                for i,t in enumerate(table):
                    info={};ch=S.select(t,prune=False,use_route=False,info=info)
                    mem=[t['cands'][k] for k in info['groups'][info['win']]] if 'win' in info else None
                    if mem and len({m['sql'] for m in mem})<2:mem=None
                    core_ch=S.select(core[i],prune=False,use_route=False)
                    if not core_ch['sql']:
                        # Legacy official() materializes this placeholder in _S.sql.
                        core_ch=dict(core_ch,sql='SELECT *')
                    if t['q'].strip()=='* I have left the chat *':
                        # Preserve the deployed response to a terminal non-SQL
                        # utterance in every arm. Keep the row in all metrics.
                        core_ch=dict(core_ch,sql=d['saved']['S'][i])
                    evidence_cols=tuple((m['slot'],(S.exq(m['sql'],t['db']) or {}).get('cols')) for m in (mem or []))
                    plan.append(dict(ch=ch,core_ch=core_ch,mem=mem,t=t,evidence_cols=evidence_cols))
                plans[ds][mode]=plan
            baseline=[p['core_ch']['sql'] for p in plans[ds]['baseline']]
            mism=[i for i,(a,b) in enumerate(zip(baseline,d['saved']['S'])) if a!=b]
            if mism:raise RuntimeError(f'{ds}: baseline core differs on {len(mism)} rows: {mism[:10]}')
            def state(p):return (p['core_ch']['sql'],p['ch']['sql'],tuple((m['slot'],m['sql']) for m in (p['mem'] or [])),p['evidence_cols'])
            affected[ds]={i for i in range(len(rows)) if any(state(plans[ds][m][i])!=state(plans[ds]['baseline'][i]) for m in MODES[1:])}
            for i in affected[ds]:
                literal_groups=[]
                for mode in MODES:
                    p=plans[ds][mode][i];allsql=[c['sql'] for c in p['t']['cands'] if c['sql']]
                    current=G.sql_literals(allsql)
                    for group in literal_groups:
                        if group['literals']==current:group['modes'].append(mode);break
                    else:literal_groups.append(dict(literals=current,modes=[mode],allsql=allsql))
                for gi,group in enumerate(literal_groups):
                    sqls=sorted({m['sql'] for mode in group['modes'] for m in (plans[ds][mode][i]['mem'] or [])})
                    if sqls:
                        arg=(f'{ds}:{i}'+(f':literals{gi}' if gi else ''),i,rows[i]['db'],tuple(sqls),tuple(group['allsql']))
                        robust_jobs.add(('robust',arg))
                        for mode in group['modes']:plans[ds][mode][i]['robust_job']=('robust',arg)
            print('PLANS',ds,'affected',len(affected[ds]),'baseline core exact match',len(rows),flush=True)
        S.exq=old_exq
        run_jobs(robust_jobs,'inference_robustness')
        pairs=set()
        for ds in plans:
            for mode in plans[ds]:
                for i in affected[ds]:
                    p=plans[ds][mode][i];mem=p['mem']
                    if not mem:continue
                    sig=work[p['robust_job']]['value']
                    p['robust_mem']=[m for m in mem if sig.get(m['sql'])==sig.get(p['ch']['sql'])]
                    for a in p['robust_mem']:
                        for b in p['robust_mem']:
                            if a['sql']<b['sql']:pairs.add(('pair',(a['sql'],b['sql'],p['t']['db'])))
        run_jobs(pairs,'structural_equivalence')
        for ds,d in data.items():
            for mode in plans[ds]:
                out=list(d['saved']['X'])
                S.exq=sig_exq if mode in ['signature','binary_signature'] else raw_exq
                for i in affected[ds]:
                    p=plans[ds][mode][i];ch=p['ch'];mem=p.get('robust_mem')
                    out[i]=p['core_ch']['sql']
                    if not mem or len({m['sql'] for m in mem})<2:continue
                    classes=[];db=p['t']['db']
                    for m in mem:
                        for C in classes:
                            a,b=sorted((m['sql'],C[0]['sql']))
                            if a==b or work[('pair',(a,b,db))]['value']:C.append(m);break
                        else:classes.append([m])
                    cur=next((C for C in classes if any(m['sql']==ch['sql'] for m in C)),None)
                    best=max(classes,key=lambda C:(len(C),C is cur))
                    if cur is not None and best is not cur and len(best)>len(cur) and out[i]==ch['sql']:
                        out[i]=S.stage2(best,db,ctx=p['t'].get('ctx'))['sql']
                if mode=='baseline':
                    mism=[i for i in affected[ds] if out[i]!=d['saved']['X'][i]]
                    if mism:raise RuntimeError(f'{ds}: baseline e286 differs on {len(mism)} rows: {mism[:10]}')
                d.setdefault('outputs',{})[mode]=out
            S.exq=old_exq
        # Import only the definitions: existing script's CLI tail must not run.
        rw={};source=(ROOT/'src/experiments/e316_paper_runs/em_rewrite_abl.py').read_text().split('split = sys.argv[1]')[0]
        exec(compile(source,'frozen_submission_rewrite','exec'),rw)
        sys.path.insert(0,str(ROOT/'src/experiments/e158_calibration_hints'))
        from h1_rule import rewrite as h1b
        labels=set()
        for ds,d in data.items():
            for mode,out in d['outputs'].items():
                final=[]
                for t,s in zip(d['rows'],out):
                    s=h1b(s,t['q'],True) or s;s=rw['rewrite'](s,t['db']) or s
                    final.append(s)
                if mode=='baseline' and final!=d['saved']['em']:
                    mism=[i for i,(a,b) in enumerate(zip(final,d['saved']['em'])) if a!=b]
                    raise RuntimeError(f'{ds}: baseline final rewrite differs at {mism[:10]}')
                # The historical six-metric comparator applies H1b to both finals.
                final=[h1b(s,t['q'],True) or s for t,s in zip(d['rows'],final)]
                d.setdefault('final',{})[mode]=final
                write_predictions(HERE/f'pred_{ds}_{mode}.sql',d['rows'],final)
                for t,s in zip(d['rows'],final):labels.add(('label',(ds,s or 'SELECT *',t['gold'],t['db'])))
        print('BASELINE full stack reproduced for both datasets',flush=True)
        run_jobs(labels,'official_six_metrics')
    report=dict(protocol='e345_dev_fullstack',datasets={})
    events=[]
    import numpy as np
    for ds,d in data.items():
        table=d['rows'];out={}
        for mode,sqls in d['final'].items():
            flags=[work[('label',(ds,s or 'SELECT *',t['gold'],t['db']))]['value'] for t,s in zip(table,sqls)]
            metrics={};di={}
            for k in ['em','ts','ex']:
                groups=defaultdict(list)
                for t,f in zip(table,flags):groups[str(t['did'])].append(f[k])
                di[k]={did:all(v) for did,v in groups.items()}
                metrics[f'QM-{k.upper()}']=100*sum(f[k] for f in flags)/len(flags)
                metrics[f'IM-{k.upper()}']=100*sum(di[k].values())/len(di[k])
            out[mode]=dict(metrics=metrics,legacy_metrics={k:(round(v/100,3)*100 if k.startswith('IM') else v) for k,v in metrics.items()})
            if mode=='baseline':baseflags=flags;basedi=di
            else:
                changes=np.array([int(di['ts'][did])-int(basedi['ts'][did]) for did in sorted(basedi['ts'])])
                rng=np.random.default_rng(345);boots=changes[rng.integers(len(changes),size=(10000,len(changes)))].mean(axis=1)*100
                out[mode].update(delta={k:metrics[k]-out['baseline']['metrics'][k] for k in metrics},
                    turn_wins=sum(f['ts'] and not b['ts'] for b,f in zip(baseflags,flags)),turn_losses=sum(b['ts'] and not f['ts'] for b,f in zip(baseflags,flags)),
                    dialogue_wins=int(sum(changes==1)),dialogue_losses=int(sum(changes==-1)),im_bootstrap_95ci=np.quantile(boots,[.025,.975]).tolist())
                for t,s,b,f,bs in zip(table,sqls,baseflags,flags,d['final']['baseline']):
                    if s!=bs:events.append(dict(dataset=ds,mode=mode,did=t['did'],tid=t['tid'],db=t['db'],q=t['q'],gold=t['gold'],before_sql=bs,after_sql=s,before=b,after=f))
            print('METRICS',ds,mode,metrics,flush=True)
        report['datasets'][ds]=out
    report['strict_improvement']={mode:all(all(v>=-1e-8 for v in d[mode]['delta'].values()) for d in report['datasets'].values()) and any(any(d[mode]['delta'][k]>1e-8 for k in ['IM-EM','IM-TS','IM-EX']) for d in report['datasets'].values()) for mode in MODES[1:]}
    (HERE/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    (HERE/'events.jsonl').write_text(''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in events))
    if 'binary_signature' in MODES:
        (HERE/'proof_cases.jsonl').write_text(''.join(json.dumps(e,ensure_ascii=False)+'\n' for d in data.values() for e in d.get('binary_proofs',[])))
    status.update(state='complete',strict_improvement=report['strict_improvement']);save()


if __name__=='__main__':
    try:main()
    except Exception as exc:
        path=HERE/'status.json';s=json.loads(path.read_text()) if path.exists() else {};s.update(state='failed',error=str(exc));path.write_text(json.dumps(s,indent=2));raise
