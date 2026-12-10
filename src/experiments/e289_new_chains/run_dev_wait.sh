#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT; E=src/experiments/e289_new_chains
until grep -q "完成 dev 原始 e289d" $E/run2.log; do sleep 20; done
$E/run_dev.sh e289s e289d_e055fp_check
