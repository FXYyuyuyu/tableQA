#!/bin/bash
set -e
. src/experiments/e552_scale/env.sh
w=src/experiments/e558_history
test "$(find $w/shared/sparc -name '*.json' | wc -l)" = 422
test "$(find $w/shared/cosql -name '*.json' | wc -l)" = 293
python -u $w/score.py >$w/score.log 2>&1
python $w/report.py
