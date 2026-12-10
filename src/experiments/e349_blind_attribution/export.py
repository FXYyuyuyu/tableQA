#!/usr/bin/env python3
import json,random,hashlib,sqlite3
from pathlib import Path
from collections import defaultdict
R=Path(__file__).resolve().parents[3];H=Path(__file__).resolve().parent

def load(path,rows):
 lines=path.read_text().splitlines();out=[];n=0;prev=None
 for t in rows:
  if prev is not None and prev!=t['did']:assert not lines[n].strip();n+=1
  out.append(lines[n]);n+=1;prev=t['did']
 return out

def main():
 E=R/'src/experiments/e345_dev_fullstack'
 rows=json.loads((R/'src/experiments/e273_select_train/cache_dev_e335ng_c.json').read_text())
 rep=json.loads((E/'report.json').read_text())['datasets']['cosql']['candidate']
 positive=set(rep['paired_dialogues']['ts']['winning_dialogues'])
 p={a:load(E/f'pred_cosql_{a}.sql',rows) for a in ['baseline','candidate']}
 by=defaultdict(list)
 for i,t in enumerate(rows):by[str(t['did'])].append(i)
 changed=[d for d,ids in by.items() if d not in positive and any(p['baseline'][i]!=p['candidate'][i] for i in ids)]
 rng=random.Random(349);rng.shuffle(changed);chosen=list(sorted(positive))+changed[:4];rng.shuffle(chosen)
 blind=[];key=[]
 for k,did in enumerate(chosen):
  ids=by[did];db=rows[ids[0]]['db'];con=sqlite3.connect(f'file:{R}/data/cosql/database/{db}/{db}.sqlite?mode=ro',uri=True)
  schema=[s for (s,) in con.execute("select sql from sqlite_master where type='table' and name not like 'sqlite_%'") if s];con.close()
  reverse=bool(rng.getrandbits(1));aa,bb=('candidate','baseline') if reverse else ('baseline','candidate')
  blind.append(dict(case=f'B{k+1:02}',schema=schema,turns=[dict(turn=int(rows[i]['tid'])+1,questions=[rows[j]['q'] for j in ids if int(rows[j]['tid'])<=int(rows[i]['tid'])],A=p[aa][i],B=p[bb][i]) for i in ids]))
  key.append(dict(case=f'B{k+1:02}',did=did,db=db,A=aa,B=bb,was_new_ts_dialogue=did in positive,indices=ids))
 (H/'blind_cases.json').write_text(json.dumps(blind,ensure_ascii=False,indent=2)+'\n')
 (H/'sealed_key.json').write_text(json.dumps(key,indent=2)+'\n')
 (H/'export_manifest.json').write_text(json.dumps(dict(n=8,positive=4,controls=4,seed=349,blind_sha256=hashlib.sha256((H/'blind_cases.json').read_bytes()).hexdigest()),indent=2)+'\n')
 print('Exported 8 anonymous dialogues; no gold or labels in blind_cases.json')
if __name__=='__main__':main()
