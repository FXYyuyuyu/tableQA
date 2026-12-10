"""Read durable progress from complete-dialogue files and the stage reports."""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
result = {}
for name,folder in [("8B",ROOT),("4B",ROOT/"q4b"),("14B",ROOT/"q14b")]:
    result[name] = {ds: len(list((folder/ds).glob("*.json"))) for ds in ("sparc","cosql")}
for phase in ("sampling","history","scale"):
    p=ROOT/phase/"status.json"
    if p.exists():
        result[phase]=json.loads(p.read_text())["state"]
if (ROOT/"scale_status.json").exists():
    result["services"]=json.loads((ROOT/"scale_status.json").read_text())
result["live"]=subprocess.run(["tmux","list-sessions","-F","#{session_name}"],capture_output=True,text=True).stdout.splitlines()
print(json.dumps(result,ensure_ascii=False))
