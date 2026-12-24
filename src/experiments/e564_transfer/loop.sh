set -eu
. src/experiments/e552_scale/env.sh
h=src/experiments/e564_transfer
ds=$1
for n in 1 2 3 4 5;do
 python -u $h/generate.py "$ds" "$n"
 python -u $h/pool.py "$ds" "$n"
 if python - "$h" "$ds" "$n" <<'PY'
from pathlib import Path
import json,sys
h,ds,n=sys.argv[1:];h=Path(h)
calls=json.load(open(h/f'calls{n}_{ds}.json'))
rows=json.load(open(h/f'pool{n}_{ds}.json'))
bad=[k for i,r in enumerate(rows) if (k:=f"{r['did']}.{r['tid']}") in calls and calls[k]['previous']!=rows[i-1]['chosen']]
print('mismatches',bad)
if bad:sys.exit(1)
(h/f'final_{ds}').write_text(n)
PY
 then exit 0;fi
done
exit 1
