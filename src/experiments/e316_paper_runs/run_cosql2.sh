#!/bin/bash
# e316 P2b 驱动(setsid nohup 启动):CoSQL 冻结配置 8 链全部在当前引擎上重跑(e220c_* 前 3 段不能逐字复现,见 cosql_check.log)
# → 先 7 链、再建 A7 门控池映射、后跑 A7 → 同步共识 τ=5 → 部署栈评估(预注册判据见 README)
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e316_paper_runs; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
echo "P2b CoSQL 全部重跑 开始 $(date +%m-%d_%H:%M)" >> $E/run.log
$PY $E/cosql_prep.py cfgs > $E/cosql_prep.log 2>&1
r() { n=$(wc -l < src/runs/e316c_$1/traces.jsonl 2>/dev/null || echo 0); [ "$n" -ge 1007 ] || $PY -m mtsql --config $E/cfg/cosql_$1.yaml > $E/cosql_$1.log 2>&1; echo "完成 CoSQL $1 $(date +%m-%d_%H:%M)" >> $E/run.log; }
(r e055fp_lesson; r edit; r e005; r chainrw) &          # 8017(端口沿用 e220 配置)
(r plan2; r e170fix; r compedit) &                       # 8018
wait
for c in e055fp_lesson plan2 edit e170fix e005 chainrw compedit; do n=$(wc -l < src/runs/e316c_$c/traces.jsonl 2>/dev/null || echo 0); [ "$n" -ge 1007 ] || { echo "P2b CoSQL $c 不完整 $n/1007,停止" >> $E/run.log; exit 1; }; done
$PY $E/cosql_prep.py poolmap >> $E/cosql_prep.log 2>&1
r a7
n=$(wc -l < src/runs/e316c_a7/traces.jsonl 2>/dev/null || echo 0); [ "$n" -ge 1007 ] || { echo "P2b CoSQL a7 不完整 $n/1007,停止" >> $E/run.log; exit 1; }
POOL="0=e316c_e055fp_lesson,1=e316c_plan2,2=e316c_edit,3=e316c_e170fix,4=e316c_e005,5=e316c_a7,6=e316c_chainrw,7=e316c_compedit"
$PY src/experiments/e237_sync_consensus/sync_consensus.py dev --mode replace --tag e316cs --min_votes 5 --pool_replace "$POOL" > $E/cosql_sync.log 2>&1
echo "完成 CoSQL 同步 $(date +%m-%d_%H:%M)" >> $E/run.log
bash $E/cosql_eval.sh > $E/cosql_eval.log 2>&1
echo "P2b CoSQL 完成 $(date +%m-%d_%H:%M)" >> $E/run.log
