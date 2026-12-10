#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e261_chain_lessons; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
until grep -q "全部完成\|引擎不一致" $E/run_build.log; do sleep 30; done
grep -q "引擎不一致" $E/run_build.log && exit 1
$PY $E/build_banks.py > $E/build_banks.log 2>&1; echo "完成 建库 $(date +%H:%M)"
r() { $PY -m mtsql --config $E/$1.yaml > $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)"; }
(r e261t_shared_e170_fix; r e261t_shared_e005; r e261t_shared_compedit_fix) & (r e261t_own_e170_fix; r e261t_own_e005; r e261t_own_compedit_fix) & wait
echo "=== 全部完成 $(date +%H:%M)"
