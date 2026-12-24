from pathlib import Path
src=(Path(__file__).resolve().parent.parent/'e552_scale/public.py').read_text()
src=src.replace("model=f'Qwen3-{size}B'","assert size=='llama'\nmodel='Meta-Llama-3.1-8B-Instruct'").replace("'/data/fxy/models/qwen3-'+size+'b'","'/data/fxy/models/'+model").replace(',enable_thinking=kwargs[\'think\']','').replace(",extra_body={'chat_template_kwargs':{'enable_thinking':kwargs['think']}}","").replace('else (8017,8018)','else (8018,8018)')
# On this CPU some joins exceed the legacy 2 s preview deadline.
# Same SELECT, read-only connection and formatting, longer timeout.
src=src.replace('hints={k:cache', """
import sqlite3,time
from contextlib import closing
old_packet=g.packet
def packet(ds,db,sql):
    item=old_packet(ds,db,sql)
    if not item.get('rows') or 'columns' not in item:
        path=H.parents[2]/'data'/ds/'database'/db/(db+'.sqlite')
        with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as con:
            deadline=time.monotonic()+120
            con.set_progress_handler(lambda:int(time.monotonic()>deadline),10000)
            cur=con.execute(sql)
            rows=cur.fetchall()
            item.update(rows=len(rows),columns=[c[0] for c in cur.description][:12],sample=[[None if x is None else str(x)[:64] for x in row[:12]] for row in rows[:3]])
    return item
g.packet=packet
hints={k:cache""")
exec(src)
