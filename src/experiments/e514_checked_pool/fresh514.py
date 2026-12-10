"""Prospective domain and surface-wording transfer on seven-turn far dependencies."""
import json
from pathlib import Path
import checked514 as check
import build513 as build
import run513 as run
import views513 as views
HERE=Path(__file__).resolve().parent/'fresh'
DOMAINS=[
 ('surveys','teams','team','team_id','inspections','inspection','minutes','sector','inspection year','inspection minutes'),
 ('logistics','terminals','terminal','terminal_id','shipments','shipment','units','zone','shipment year','shipment units'),
 ('workshops','studios','studio','studio_id','lessons','lesson','hours','area','lesson year','lesson hours')]
def main():
    HERE.mkdir(exist_ok=True)
    build.HERE=run.HERE=views.HERE=HERE
    build.DOMAINS=views.DOMAINS=DOMAINS
    check.domains.update({d[0]:d for d in DOMAINS})
    build.build()
    docs=[d for d in check.read(HERE/'dialogues.json') if d['condition']=='far']
    for d in docs:
        ts=d['turns']; t=ts[0];t['q']=t['q'].replace('give me the IDs of','record the identifiers of')
        ts[1:5]=list(reversed(ts[1:5]))
        ts[-1]['q']=ts[-1]['q'].replace('give each member ID','return each member ID').replace('give the name of each member','return each member’s name').replace('give the names of members','return the names of members')
    (HERE/'dialogues.json').write_text(json.dumps(docs,indent=1))
    run.run()
    views.main()
    base={(r['family'],r['condition'],r['turn']-1):r for r in check.read(HERE/'predictions.json') if r['arm']=='base'}
    out=check.evaluate(check.read(HERE/'views.json'),{(d['family'],d['condition']):d for d in docs},base)
    (HERE/'checked.json').write_text(json.dumps(out))
if __name__=='__main__':main()
