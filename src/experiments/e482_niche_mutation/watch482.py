"""Queue scoring in a separate process once each complete panel is present."""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent


def ready(method,ds):
    plan=json.loads((HERE/f'{method}_plan_{ds}.json').read_text())
    expected=plan if method=='empty' else [r for r in plan['dialogues'] if any(x['route'] for x in r['exposures'])]
    return all((HERE/f'{method}_dialogs'/f"{ds}-{r['did']}.json").is_file() for r in expected)


def main():
    pending=[(m,ds) for m in ('empty','niche') for ds in ('sparc','cosql')
             if not (HERE/f'{m}_report_{ds}.json').is_file()]
    print('queued',pending,flush=True)
    while pending:
        for method,ds in pending[:]:
            if ready(method,ds):
                rc=subprocess.run([sys.executable,str(HERE/'score482.py'),method,ds]).returncode
                print(method,ds,'scoring exit',rc,flush=True)
                pending.remove((method,ds))
            elif subprocess.run(['tmux','has-session','-t',f'=e482_{ds}'],capture_output=True).returncode:
                print(method,ds,'generation session ended before all dialogues completed',flush=True)
                pending.remove((method,ds))
        if pending:
            time.sleep(15)


if __name__=='__main__':
    main()
