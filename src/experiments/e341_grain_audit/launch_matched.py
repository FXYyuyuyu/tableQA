#!/usr/bin/env python3
"""Own only these four experiment processes; persist progress and automatic acceptance."""
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
os.chdir(ROOT)
os.environ.update(PYTHONPATH='src',NO_PROXY='localhost,127.0.0.1',R2_PREC='1',NP='8')


def main():
    plan=json.loads((HERE/'matched_plan.json').read_text())
    children={}; handles=[]
    started=time.monotonic()
    status=dict(state='generating',protocol=plan['protocol'])
    def save():
        status['updated_at']=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
        tmp=HERE/'matched_status.tmp'
        tmp.write_text(json.dumps(status,ensure_ascii=False,indent=2))
        tmp.replace(HERE/'matched_status.json')
    try:
        for ds,p in plan['datasets'].items():
            for arm in ('match','control'):
                name=f"e341{p['tag']}_ft_{arm}"
                log=open(HERE/f'gen_{ds}_{arm}.log','a');handles.append(log)
                children[name]=subprocess.Popen([sys.executable,str(HERE/'run_matched.py'),p['tag'],arm],stdout=log,stderr=subprocess.STDOUT)
        while True:
            runs={}
            for ds,p in plan['datasets'].items():
                for arm in ('match','control'):
                    name=f"e341{p['tag']}_ft_{arm}"
                    rows=[]
                    for line in (ROOT/'src/runs'/name/'traces.jsonl').read_text().splitlines():
                        try:rows.append(json.loads(line))
                        except json.JSONDecodeError:pass # writer may be in its final line; scoring checks strictly
                    runs[name]=dict(total=len(rows),expected=p['total'],reused=p['total']-p['regenerate'],
                                    generated=len(rows)-(p['total']-p['regenerate']),target_generate=p['regenerate'],
                                    exit_code=children[name].poll(),empty_sql=sum(not r['pred_sql'] for r in rows))
            status['runs']=runs;save()
            if all(c.poll() is not None for c in children.values()):break
            if time.monotonic()-started>6*3600:raise TimeoutError('6-hour generation limit')
            time.sleep(15)
        if any(c.returncode for c in children.values()):raise RuntimeError('generation failed; inspect per-arm logs')
        status['state']='evaluating';save()
        with open(HERE/'eval_matched.log','w') as log:
            subprocess.run([sys.executable,str(HERE/'eval_matched.py')],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)
        report=json.loads((HERE/'matched_report.json').read_text())
        status.update(state='complete',gate=report['first_turn_gate'],note='First-turn only. Full predicted-history train required before any IM/dev claim.')
        save()
    except Exception as exc:
        status.update(state='failed',error=str(exc));save()
        for child in children.values():
            if child.poll() is None:child.terminate()
        raise
    finally:
        for handle in handles:handle.close()


if __name__=='__main__':main()
