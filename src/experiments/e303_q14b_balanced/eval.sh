#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT; E=src/experiments/e303_q14b_balanced; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1
until grep -q "生成完成" $E/run.log; do sleep 30; done
exec 9>/data/fxy/.chan_eval.lock; flock 9
for r in plan2_nt chainrw_nt a7_nt; do CHAN_OUT=src/experiments/e268_value_audit/chan_eval_r2p.json $PY src/experiments/reserve_pool/chan_eval.py src/runs/q14b_e303_$r > /dev/null 2>&1; done
flock -u 9
$PY $E/diag.py 2>&1 | grep -v -i "warn\|AST v\|it/s\|内聚度\|关系  \|执行签名  \|端到端\|^===\|^$" > $E/diag.log
echo "=== 诊断完成 $(date +%H:%M)" >> $E/run.log
