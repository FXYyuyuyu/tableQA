#!/usr/bin/env python3
"""Called only after the fixed full-train gate; no interactive approval needed."""
import json,os,subprocess,sys
from pathlib import Path
import yaml
H=Path(__file__).resolve().parent;R=H.parents[2]

def main():
    report=json.loads((H/'report.json').read_text());position=report['dev_position']
    if position is None:return
    D=R/'src/experiments/e366_semantic_fullstack';D.mkdir(exist_ok=True)
    (D/'PREREG.md').write_text('# e366：e364事前固定train过门后的统一dev确认\n\n仅按e364/PREREG.md的固定位置'+position+'运行，不扫槽。控制与semantic完整生成，原七链历史不变，新两解释保持自身历史。原七链baseline/e358/控制对/semantic对完整栈；TS/EX主项，EM辅助。不得按dev数据集切换；失败不改参数。无e365旧槽filter叠加。\n')
    for ds in ['sparc','cosql']:
        cfg=yaml.safe_load((H/f'cfg_{ds}.yaml').read_text());cfg.update(run_name=f'e366_{ds}',split='dev',dialog_ids='')
        (D/f'cfg_{ds}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
    # Exact same generator body, only dataset split and output directory differ.
    generator="""import os,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
os.environ['E364_TRANSPORT_LOG']=str(H)
sys.path[:0]=[str(R/'src'),str(R/'src/experiments/e364_semantic_beam')]
import mtsql.llm.client as client
from stream_transport import StreamingClient
client.LLMClient=StreamingClient
s=(R/'src/experiments/e364_semantic_beam/generate.py').read_text()
old="raw=load_dialogues(ds,'train');ids=json.loads((R/cfg.dialog_ids).read_text());dialogs=[raw[i] for i in ids]"
assert s.count(old)==1
s=s.replace(old,"raw=load_dialogues(ds,'dev');dialogs=raw")
exec(compile(s,__file__,'exec'),globals())
"""
    (D/'generate.py').write_text(generator)
    processes=[]
    for ds in ['sparc','cosql']:
        log=(D/f'generate_{ds}.log').open('a')
        processes.append(subprocess.Popen([sys.executable,'-u',str(D/'generate.py'),ds],cwd=R,stdout=log,stderr=subprocess.STDOUT))
    codes=[p.wait() for p in processes]
    if any(codes):raise RuntimeError('Incomplete dev generation, no evaluation')
    code=subprocess.call([sys.executable,'-u',str(H/'dev_stack.py'),str(D),position],cwd=R)
    if code:raise RuntimeError('Dev full-stack evaluation failed')

if __name__=='__main__':main()
