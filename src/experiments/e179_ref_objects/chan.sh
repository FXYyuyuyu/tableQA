#!/bin/bash
# 两个 dev 运行都完成后依次做通道评测(chan_eval.json 只能单进程改写)
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e179_ref_objects
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
until grep -q "生成完成" $D/queue_dev_A6.log && grep -q "生成完成" $D/queue_dev_A6b.log; do sleep 30; done
cp src/experiments/reserve_pool/chan_eval.json src/experiments/reserve_pool/chan_eval.json.bak_e179
for r in e179d_opfirst_a6 e179d_opfirst_a6b; do
  echo "=== $(date +%H:%M:%S) 通道评测 $r"
  PYTHONPATH=src:. $PY src/experiments/reserve_pool/chan_eval.py src/runs/$r 2>&1 | grep -v Warning | grep "全量\|首轮 \|追问轮"
done
echo "=== 全部完成 $(date +%H:%M:%S)"
