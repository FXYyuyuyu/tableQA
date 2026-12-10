"""Reuse calibration only when both original API and engine PIDs are still alive."""
import hashlib,json,re
from pathlib import Path
H=Path(__file__).resolve().parent;P=H.parent/'e376_chainrw_retrieval'
check=(P/'engine_check.log').read_text();assert check.strip().endswith('引擎一致') and check.count('8017 True 8018 True')==6
records=[]
for port in [8017,8018]:
 s=(P/f'service_{port}.log').read_text();apis=set(re.findall(r'APIServer pid=(\d+)',s));engines=set(re.findall(r'EngineCore pid=(\d+)',s));assert len(apis)==len(engines)==1
 for kind,pids in [('api',apis),('engine',engines)]:
  pid=next(iter(pids));proc=Path('/proc')/pid;assert proc.exists(), 'Service restarted; require fresh six-prompt calibration'
  cmd=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode();stat=(proc/'stat').read_text()
  if kind=='api':assert f'--port {port}' in cmd and '/data/fxy/models/qwen3-8b' in cmd
  # Spawned engine workers do not expose the launcher's complete environment.
  if kind=='api':
   env=(proc/'environ').read_bytes().split(b'\0');assert b'VLLM_BATCH_INVARIANT=1' in env
  records.append(dict(port=port,kind=kind,pid=int(pid),start_ticks=stat[stat.rfind(')')+2:].split()[19]))
report=dict(calibration_reused=True,reference_sha256=hashlib.sha256(check.encode()).hexdigest(),services=records)
(H/'engine_identity.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
