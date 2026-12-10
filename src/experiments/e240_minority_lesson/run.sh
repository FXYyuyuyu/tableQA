#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
export PYTHONPATH=src:.
(PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python src/experiments/e237_sync_consensus/sync_consensus.py dev --mode replace --tag e240L --minority_lesson src/experiments/e226_follow_reflect/bank_final.jsonl > src/experiments/e240_minority_lesson/run_L.log 2>&1) &
(PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python src/experiments/e237_sync_consensus/sync_consensus.py dev --mode replace --tag e240P --minority_lesson src/experiments/e226_follow_reflect/bank_final.jsonl --placebo > src/experiments/e240_minority_lesson/run_P.log 2>&1) &
wait
for T in e240L e240P; do X=""; i=0; for r in e215d_e055fp_lessonfirst e139_plan2 e139_edit e224d_e170_fix e139_e005 e179d_opfirst_a7 e142_chainrw_bankv2 e224d_compedit_fix; do X="$X$([ $i -gt 0 ] && echo ,)$i=${T}_$r"; i=$((i+1)); done
  src/experiments/e236_pool_prev_hint/stack.sh $T "$X"; done
echo "=== 完成 $(date +%H:%M)"
