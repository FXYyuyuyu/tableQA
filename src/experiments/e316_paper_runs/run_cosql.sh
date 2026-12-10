#!/bin/bash
# e316 P2 驱动(setsid nohup 启动):CoSQL 冻结配置 —— 复用核对 → 槽 3 新跑(e170 + 链内形状修正)→ 同步共识 τ=5 → 部署栈评估
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e316_paper_runs; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
export PYTHONPATH=src:.
echo "P2 CoSQL 开始 $(date +%m-%d_%H:%M)" >> $E/run.log
$PY $E/cosql_check.py > $E/cosql_check.log 2>&1 || { echo "CoSQL 复用核对未通过(见 cosql_check.log),停止 $(date +%m-%d_%H:%M)" >> $E/run.log; exit 1; }
tail -1 $E/cosql_check.log >> $E/run.log
n=$(wc -l < src/runs/e316c_e170fix/traces.jsonl 2>/dev/null || echo 0)
[ "$n" -ge 1007 ] || $PY -m mtsql --config $E/cfg/cosql_e170fix.yaml > $E/cosql_e170fix.log 2>&1
n=$(wc -l < src/runs/e316c_e170fix/traces.jsonl 2>/dev/null || echo 0); [ "$n" -ge 1007 ] || { echo "e316c_e170fix 不完整 $n/1007,停止" >> $E/run.log; exit 1; }
echo "完成 CoSQL 槽 3 $(date +%m-%d_%H:%M)" >> $E/run.log
POOL="0=e220c_e055fp_lesson,1=e220c_plan2,2=e220c_edit,3=e316c_e170fix,4=e220c_e005,5=e220c_a7,6=e220c_chainrw,7=e220c_compedit"
$PY src/experiments/e237_sync_consensus/sync_consensus.py dev --mode replace --tag e316cs --min_votes 5 --pool_replace "$POOL" > $E/cosql_sync.log 2>&1
echo "完成 CoSQL 同步 $(date +%m-%d_%H:%M)" >> $E/run.log
bash $E/cosql_eval.sh > $E/cosql_eval.log 2>&1
echo "P2 CoSQL 完成 $(date +%m-%d_%H:%M)" >> $E/run.log
