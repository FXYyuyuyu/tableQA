import json,os,shutil,subprocess,sys
from pathlib import Path
import yaml
H=Path(__file__).resolve().parent;R=H.parents[2]

def main():
    report=json.loads((H/'report.json').read_text());position=report['dev_position']
    if position is None:return
    D=R/'src/experiments/e369_reflection_fullstack';D.mkdir(exist_ok=True)
    (D/'PREREG.md').write_text('# e369：e368固定双train门通过后的完整dev\n\n按train固定位置'+position+'，三候选同方法/资源，baseline/e358/三个新候选各完整栈。TS/EX为主、EM辅助，不按dev改位置/阈值，不自动部署。\n')
    manifest=json.loads((H/'bank_manifest.json').read_text())
    for name in list(manifest['files'])+['bank_manifest.json']:shutil.copy2(H/name,D/name)
    for ds,tag in [('sparc','s'),('cosql','c')]:
        cfg=yaml.safe_load((H/f'cfg_{ds}.yaml').read_text());cfg.update(split='dev',run_name=f'e369_{ds}',dialog_ids='',lesson_bank=str((D/'base_bank_reviewed.jsonl').relative_to(R)),demo_drop=str((D/'demo_drop_union.json').relative_to(R)));(D/f'cfg_{ds}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
        rows=json.loads((R/f'src/experiments/e273_select_train/cache_dev_e335ng_{tag}.json').read_text());(D/f'pool_input_{ds}.jsonl').write_text(''.join(json.dumps(dict(did=str(t['did']),tid=int(t['tid']),db=t['db'],q=t['q'],sqls=[c['sql'] for c in t['cands'][:7]]),ensure_ascii=False)+'\n' for t in rows))
    processes=[]
    env=dict(os.environ,REFLECTION_EXPERIMENT_DIR=str(D))
    for ds in ['sparc','cosql']:
        f=(D/f'generate_{ds}.log').open('a');processes.append(subprocess.Popen([sys.executable,'-u',str(H/'generate.py'),ds],cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT))
    codes=[p.wait() for p in processes]
    if any(codes):raise RuntimeError('Incomplete dev generation, no score')
    subprocess.run([sys.executable,'-u',str(H/'dev_stack.py'),str(D),position],cwd=R,check=True)

if __name__=='__main__':main()
