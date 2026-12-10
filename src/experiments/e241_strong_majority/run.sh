#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
export PYTHONPATH=src:.
/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python src/experiments/e225_follow_form/check_engine.py > src/experiments/e241_strong_majority/check_engine.log 2>&1 || { echo "引擎不一致,停止"; exit 1; }
/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python src/experiments/e237_sync_consensus/sync_consensus.py dev --mode replace --tag e241 --min_votes 5 > src/experiments/e241_strong_majority/run_sync.log 2>&1
X=""; i=0; for r in e215d_e055fp_lessonfirst e139_plan2 e139_edit e224d_e170_fix e139_e005 e179d_opfirst_a7 e142_chainrw_bankv2 e224d_compedit_fix; do X="$X$([ $i -gt 0 ] && echo ,)$i=e241_$r"; i=$((i+1)); done
src/experiments/e236_pool_prev_hint/stack.sh e241 "$X"
echo "=== 完成 $(date +%H:%M)"
