import json
from pathlib import Path
import fresh514 as fresh
import checked514 as check
import run513
from feedback514 import solve
ROOT=Path(__file__).resolve().parent
DOMS=[('parks','gardens','garden','garden_id','bookings','booking','hours','district','booking year','booking hours'),('archives','offices','office','office_id','filings','filing','pages','sector','filing year','filing pages'),('astronomy','arrays','array','array_id','scans','scan','minutes','zone','scan year','scan minutes')]
if __name__=='__main__':
    # Evaluate frozen feedback policy on three new domains using the same task templates.
    fresh.HERE=ROOT/'confirm';fresh.DOMAINS=DOMS;fresh.main()
    out=solve(check.read(fresh.HERE/'views.json'),fresh.HERE,DOMS)
    (fresh.HERE/'feedback.json').write_text(json.dumps(out,indent=1))
    for folder,domains in [(check.OLD, __import__('build513').DOMAINS), (ROOT/'fresh',[])]:
        # Restore source-specific execution worlds for the cached cohorts.
        import importlib,build513
        if folder==check.OLD:domains=importlib.reload(build513).DOMAINS
        else:domains=[('surveys','teams','team','team_id','inspections','inspection','minutes','sector','inspection year','inspection minutes'),('logistics','terminals','terminal','terminal_id','shipments','shipment','units','zone','shipment year','shipment units'),('workshops','studios','studio','studio_id','lessons','lesson','hours','area','lesson year','lesson hours')]
        run513.HERE=folder;run513.execute.cache_clear()
        out=solve(check.read(folder/'views.json'),folder,domains)
        (ROOT/('pilot_feedback.json' if folder==check.OLD else 'fresh_feedback.json')).write_text(json.dumps(out,indent=1))
