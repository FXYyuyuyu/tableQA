"""Resume the existing label pool only after the diagnostic pool has closed."""
import json,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]

def write(value):
    p=H/'evaluation_status.tmp';p.write_text(json.dumps(value,indent=2)+'\n');p.replace(H/'evaluation_status.json')

def main():
    deadline=time.monotonic()+600
    while True:
        p=H/'label_recovery_status.json'
        if p.exists():
            state=json.loads(p.read_text())
            if state['state']!='complete':raise RuntimeError('Unknown label recovery failed; no score')
            break
        if time.monotonic()>deadline:raise TimeoutError('Diagnostic pool did not finish; no competing pool started')
        time.sleep(5)
    write(dict(state='resuming_complete_evaluation',note='Cached valid labels retained; identity-column witness only; no partial accuracy'))
    with (H/'evaluate_recovery.log').open('a') as log:
        subprocess.run([sys.executable,'-u',str(H/'evaluate.py')],cwd=R,stdout=log,stderr=subprocess.STDOUT,check=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:write(dict(state='failed',error=repr(exc)));raise
