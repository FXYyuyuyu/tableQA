#!/bin/bash
# e334 v2:witness2(值不抄证据 / RETURN 行 / 正见证空或报错 ⇒ 确定性重规划)CoSQL train 镜像两半 → 合并 → cand_eval(G1/G2,同预注册)+ kinds。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1
D=src/experiments/e334_witness_chain; L=$D/run_v2.log
echo "开始 $(date +%m-%d_%H:%M)" >> $L
for h in a b; do ( $PY -m mtsql --config $D/cfg/witness2_$h.yaml > $D/gen2_$h.log 2>&1; echo "生成完成 $h $(date +%m-%d_%H:%M)" >> $L ) & done; wait
$PY $D/merge.py e327t_plain e334t_witness2 e334t_witness2_a e334t_witness2_b >> $L 2>&1 || exit 1
F='warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$'
$PY src/experiments/e327_cosql_followup_gen/cand_eval.py e334t_witness2 2>&1 | grep -v -i "$F" > $D/cand_eval_v2.log
$PY $D/kinds.py e334t_witness2 2>&1 | grep -v -i "$F" > $D/kinds_v2w2.log
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
