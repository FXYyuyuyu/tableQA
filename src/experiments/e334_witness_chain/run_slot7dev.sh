#!/bin/bash
# e334 步骤 14:train 筛出的槽 7 候选 dev 静态确认(门控池、当前代码、无路由;对空槽 / 对原 8 链)。只用已有 dev 运行。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8
D=src/experiments/e334_witness_chain; F='warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$'
RS=$(echo e215d_e055fp_lessonfirst e139_plan2 e139_edit e224d_e170_fix e139_e005 e179d_opfirst_a7 e142_chainrw_bankv2 | tr ' ' '\n' | sed 's/^/e316rs_e316r_/' | paste -sd,),e316rs_e312d_p7
CG=$(echo e055fp_lesson plan2 edit e170fix e005 a7 chainrw compedit | tr ' ' '\n' | sed 's/^/e316cs_e316c_/' | paste -sd,)
DSN=SParC RUNS=$RS $PY $D/slot7dev.py e253d_compedit e253d_e170 e318d_plan1 e302d_plan2_nt 2>&1 | grep --line-buffered -v -i "$F" > $D/slot7dev_sparc.log
DSN=CoSQL RUNS=$CG $PY $D/slot7dev.py e318c_plan1 2>&1 | grep --line-buffered -v -i "$F" > $D/slot7dev_cosql.log
echo DONE >> $D/slot7dev_cosql.log
