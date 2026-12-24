"""Apply the same e552 full selector and guard to model-specific frozen private slots."""
from pathlib import Path
import sys
home=Path(__file__).resolve().parent
if sys.argv[1]=="llama" and int(sys.argv[2])>0:
    import os
    os.execv(sys.executable,[sys.executable,"-u",str(home/"incremental.py"),*sys.argv[1:]])
src=(home.parent/'e552_scale/score.py').read_text()
history=sys.argv[1]=='history'
src=src.replace("['4','14','8'] if step==0 else [size]","['private','shared'] if history else ['llama']")
src=src.replace("('4','14')","sizes").replace("SCALE=E/'e473_e422_scale'","SCALE=E/'e474_e422_backbones'")
src=src.replace("prefix=SCALE/f'q{model}b'",'''if history:
        raw=[]
        for r in rows:
            if not r['tid']:
                path=H/'shared' if model=='shared' else E/'e396_dev_history'
                turns=read(path/ds/(r['did']+'.json'))
            t=r['tid']
            candidates=turns[t]['chains'] if model=='shared' else turns['turns'][t]['arms']['independent']['chains'][:6]
            assert len(candidates)==6 and all(c['question']==r['q'] and c['db_id']==r['db'] and c['source_slot']==i for i,c in enumerate(candidates))
            raw.append([c['pred_sql'] or '' for c in candidates])
        return raw
    prefix=SCALE/model''').replace("f'Qwen3-{model}B'","'Meta-Llama-3.1-8B-Instruct'").replace("and len(item['requests'])==1","")
src=src.replace("            sites=plan(ds,pair[0])","            if history: continue\n            sites=plan(ds,pair[0])")
src=src.replace("SCALE/'evaluation/work_cache.pkl'","(E/'e396_dev_history/history/work_cache.pkl' if history else SCALE/'evaluation_llama/work_cache.pkl')")
src=src[:src.index('        previous_scale=')]+'''        if not history:
            old=read(SCALE/f'paired_llama_{ds}.json')
            assert all(r['coverage']['sixllama']==v['arms']['llama']['slots'][:6] for r,v in zip(records,old))
        else:
            assert all(r['coverage']['sixprivate']==r['coverage']['sixshared'] for r in records if not r['tid'])
'''+src[src.index("    else:\n        calls=read(H/f'calls_"):]
exec(src)
