"""Remove only the membership predicate inserted by the compiler, on fixed local histories."""
from pathlib import Path
import sys,os
H=Path(__file__).resolve().parent;E=H.parent
sys.path.insert(0,str(E/'e462_referent_generation'))
from run_trial import g,_extract_sql
sys.path.insert(0,str(E/"e462_referent_generation"))
from score import comparison,paired_counts,score_job,trial
from concurrent.futures import ProcessPoolExecutor

def run():
    import select_pool as replay
    replay.HERE=H
    variants={}
    for ds in ('sparc','cosql'):
        items=replay.prepare(ds)
        clean=[]
        for index,row,archive,proposals,sel,ref in items:
            t=g.read(H/'dialogs'/f"mirror-{ds}-{row['did']}.json")[row['tid']]['arms']['local']
            asc={'local':proposals['local'],'without':proposals['local']}
            if t['used']:
                resp=g.read(H/'requests'/(t['requests'][0]+'.json'))['text']
                dbpath=str(g.ROOT/'data'/ds/'database'/row['db']/(row['db']+'.sqlite'))
                reconstructed='SQL: '+_extract_sql(resp)
                asc['without']=g.snap_literals(g.structured_postprocess(reconstructed,dbpath),g.build_value_map(dbpath))
            clean.append((index,row,archive,asc,sel,ref))
        variants[ds]=clean
    replay.HERE=H/'compiler_ablation'
    replay.HERE.mkdir(exist_ok=True)
    # Supply the production data path directly for this nested output directory.
    original_submit=replay.submit
    def submit(q,sql,path,state):
        return original_submit(q,sql,g.ROOT/'data'/Path(*path.parts[-4:]),state)
    replay.submit=submit
    replay.prepare=lambda ds:variants[ds]
    os.chdir(g.ROOT)
    replay.main()
    report={}
    for ds in ('sparc','cosql'):
        rows=g.read(replay.HERE/f'pool_{ds}.json')
        main=g.read(H/f'paired_{ds}.json')
        jobs={('train',ds,r['db'],s,r['gold']) for r in rows for arm in ['without','local'] for s in [r['arms'][arm]['sql'],r['arms'][arm]['candidates'][2]]}
        with ProcessPoolExecutor(8) as ex:cache=dict(ex.map(score_job,jobs,chunksize=3))
        win=loss=0
        for r,prev in zip(rows,main):
            assert (r['did'],r['tid'],r['db'],r['arms']['local'])==(prev['did'],prev['tid'],prev['db'],prev['arms']['local'])
            scores=lambda s:cache['train',ds,r['db'],s,r['gold']]
            r['labels']={a:scores(r['arms'][a]['sql']) for a in ('local','without')}
            l,b=[scores(r['arms'][a]['candidates'][2])['ts'] for a in ('local','without')]
            win+=l>b;loss+=b>l
        report[ds]=dict(slot_ts=[win,loss],counts=paired_counts(rows,'local','without'),interval=comparison(rows,'local','without')['ci'])
    g.write(replay.HERE/'report.json',report)
if __name__=='__main__':run()
