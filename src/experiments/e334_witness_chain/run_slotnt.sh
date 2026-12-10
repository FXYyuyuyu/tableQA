#!/bin/bash
# e334 步骤 20(零 GPU):同范式换关 think —— 槽 6 chainrw / 槽 5 opfirst_a7 换成各自无 think 版(e302),底池 = 7 链(槽 7 空);SParC train / dev 静态。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8
D=src/experiments/e334_witness_chain; F='warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$'
RS=$(echo e215d_e055fp_lessonfirst e139_plan2 e139_edit e224d_e170_fix e139_e005 e179d_opfirst_a7 e142_chainrw_bankv2 | tr ' ' '\n' | sed 's/^/e316rs_e316r_/' | paste -sd,),e316rs_e312d_p7
for k in 6 5; do c=$([ $k = 6 ] && echo chainrw_nt || echo a7_nt)
  SLOT=$k TMO=1200 $PY $D/slot7.py sparc e302t_$c 2>&1 | grep --line-buffered -v -i "$F" | sed "s/^/槽$k /" >> $D/slotnt.log
  SLOT=$k DSN=SParC RUNS=$RS $PY $D/slot7dev.py e302d_$c 2>&1 | grep --line-buffered -v -i "$F" | sed "s/^/槽$k /" >> $D/slotnt.log
done
echo 全部完成 >> $D/slotnt.log
