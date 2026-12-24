#!/bin/bash
set -e
w=src/experiments/e558_history
. src/experiments/e552_scale/env.sh
for port in 8017 8018;do until curl -sf 127.0.0.1:$port/v1/models | grep -q Qwen3-8B; do sleep 4;done;done
python -u $w/history.py sparc >$w/sparc.log 2>&1 &
pid=$!
python -u $w/history.py cosql >$w/cosql.log 2>&1
wait $pid
