#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
MV=4 src/experiments/e289_new_chains/run_dev.sh e294a e289vd_e055fp_check
cp src/experiments/e289_new_chains/result_dev_e294a.log src/experiments/e294_sync4/result_dev.log
echo "=== dev 完成 $(date +%H:%M)" >> src/experiments/e294_sync4/run.log
