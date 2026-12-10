#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e303_q14b_balanced; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
echo "开始 $(date +%H:%M)" > $E/run.log
src/experiments/e256_scale/serve_tp2.sh /data/fxy/models/qwen3-14b Qwen3-14B > $E/serve14.log 2>&1; cat $E/serve14.log >> $E/run.log
grep -q "就绪" $E/serve14.log || { echo "14B 起服务失败" >> $E/run.log; }
r() { $PY -m mtsql --config $E/q14b_e303_$1.yaml > $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)" >> $E/run.log; }
grep -q "就绪" $E/serve14.log && { (r plan2_nt) & (r chainrw_nt) & (r a7_nt) & wait; }
echo "=== 生成完成 $(date +%H:%M)" >> $E/run.log
src/experiments/e256_scale/serve.sh /data/fxy/models/qwen3-8b Qwen3-8B > $E/serve8.log 2>&1; cat $E/serve8.log >> $E/run.log
for i in 1 2 3; do $PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine.log 2>&1 && break; echo "引擎不一致,重启 8017(第 $i 次)" >> $E/run.log; done
tail -1 $E/check_engine.log >> $E/run.log
echo "=== 全部完成 $(date +%H:%M)" >> $E/run.log
