import importlib.util,json,os,time
from pathlib import Path
H=Path(__file__).resolve().parent
while True:
    p=H.parent/'workflow_status.json'
    if p.exists() and json.loads(p.read_text()).get('state')=='pilot_complete_waiting_review':break
    if p.exists() and json.loads(p.read_text()).get('state')=='pilot_failed':raise RuntimeError('Pilot infrastructure failure; no overlapping audit launched')
    time.sleep(15)
spec=importlib.util.spec_from_file_location('grounded_reflection_builder',H.parent/'build_resources.py');V=importlib.util.module_from_spec(spec);spec.loader.exec_module(V)
V.B.H=H;V.B.SKIP_UNSUPPORTED_REFERENCE=False;V.B.StreamingClient.chat.__globals__['H']=H;os.environ['E364_TRANSPORT_LOG']=str(H)
V.B.main()
