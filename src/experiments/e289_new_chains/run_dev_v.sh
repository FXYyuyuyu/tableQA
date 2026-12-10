#!/bin/bash
# e289v dev(第二次查看,V 项修正后):槽 0 独立运行 → 7 链同步 → 部署栈 → e286 代表 → EM6 + H1b → 对 e286
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e289_new_chains; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine_dv.log 2>&1 || { echo "引擎不一致" >> $E/run_dev.log; exit 1; }
$PY -m mtsql --config $E/e289vd_e055fp_check.yaml > $E/run_e289vd.log 2>&1
echo "完成 dev 原始 e289vd $(date +%H:%M)" >> $E/run_dev.log
$E/run_dev.sh e289v e289vd_e055fp_check
