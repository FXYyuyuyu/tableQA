#!/bin/sh
set -eu
. src/experiments/e547_public_state/env.sh
python "$p/stack.py" 0
mkdir -p "$p/requests/sparc" "$p/requests/cosql"
for ds in sparc cosql; do python "$p/extra.py" "$ds"; done
sh "$p/run.sh"
sh "$p/simple.sh"
sh "$p/gate.sh"
python "$p/input_cost.py"
python "$p/report547.py"
python "$p/diagnostic.py"
