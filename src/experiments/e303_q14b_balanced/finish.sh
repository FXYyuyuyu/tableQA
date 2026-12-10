#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e303_q14b_balanced; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
echo "=== 生成完成3(run2.sh 的 wait 被 vLLM 子进程卡住,手动续跑)$(date +%H:%M)" >> $E/run.log
src/experiments/e256_scale/serve.sh /data/fxy/models/qwen3-8b Qwen3-8B >> $E/run.log 2>&1
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine.log 2>&1; tail -1 $E/check_engine.log >> $E/run.log
export R2_PREC=1; exec 9>/data/fxy/.chan_eval.lock; flock 9
for r in plan2_nt chainrw_nt a7_nt; do CHAN_OUT=src/experiments/e268_value_audit/chan_eval_r2p.json $PY src/experiments/reserve_pool/chan_eval.py src/runs/q14b_e303_$r > $E/chan_$r.log 2>&1; done
flock -u 9
$PY $E/diag.py 2>&1 | grep -v -i "warn\|AST v\|it/s\|内聚度\|关系  \|执行签名  \|端到端\|^===\|^$" > $E/diag.log
echo "=== 全部完成3 $(date +%H:%M)" >> $E/run.log
