"""Score each validation mirror only after its scheduled suffixes are complete."""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent


def remaining(ds):
    plan=json.loads((HERE/f'plan_{ds}.json').read_text())
    return [r['did'] for r in plan['dialogues'] if r['route'] and
            not (HERE/'dialogs'/f"{ds}-{r['did']}.json").exists()]


def main():
    pending=[ds for ds in ('sparc','cosql') if not (HERE/f'report_{ds}.json').exists()]
    print('queued',pending,flush=True)
    failed=False
    while pending:
        for ds in pending[:]:
            missing=remaining(ds)
            if not missing:
                rc=subprocess.run([sys.executable,str(HERE/'score483.py'),ds]).returncode
                print(ds,'scoring exit',rc,flush=True)
                failed |= rc!=0
            elif subprocess.run(['tmux','has-session','-t',f'=e483_{ds}'],capture_output=True).returncode:
                print(ds,'generation stopped with missing dialogues',missing,flush=True)
                failed=True
            else:
                continue
            pending.remove(ds)
        if pending:
            time.sleep(15)
    return int(failed)


if __name__=='__main__':
    raise SystemExit(main())
