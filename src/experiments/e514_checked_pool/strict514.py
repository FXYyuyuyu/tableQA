"""Zero additional calls, using the same verification in every length condition."""
import json
import runpy
from pathlib import Path
import checked514 as checks
import feedback514 as feedback
import run513
from build513 import DOMAINS
from confirm514 import DOMS
from fresh514 import DOMAINS as FRESH
HERE=checks.HERE
for folder,domains,key in [(checks.OLD,DOMAINS,'original'),(HERE/'fresh',FRESH,'explore'),(HERE/'confirm',DOMS,'confirm')]:
    run513.HERE=folder
    run513.execute.cache_clear()
    records=feedback.solve(checks.read(folder/'views.json'),folder,domains,conditions=('short','near','far'),allow_feedback=False)
    (HERE/f'strict_{key}.json').write_text(json.dumps(records,indent=1))
