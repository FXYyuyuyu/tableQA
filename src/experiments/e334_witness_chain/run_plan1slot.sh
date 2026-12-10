#!/bin/bash
# e334 步骤 21(零 GPU):槽 1 plan2(两次调用)→ plan1(一次调用，e318 已有运行),底池 7 链(槽 7 空),四划分静态。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8
D=src/experiments/e334_witness_chain; F='warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$'; O=$D/plan1slot.log
RS=$(echo e215d_e055fp_lessonfirst e139_plan2 e139_edit e224d_e170_fix e139_e005 e179d_opfirst_a7 e142_chainrw_bankv2 | tr ' ' '\n' | sed 's/^/e316rs_e316r_/' | paste -sd,),e316rs_e312d_p7
CG=$(echo e055fp_lesson plan2 edit e170fix e005 a7 chainrw compedit | tr ' ' '\n' | sed 's/^/e316cs_e316c_/' | paste -sd,)
SLOT=1 TMO=1200 $PY $D/slot7.py sparc e318t_plan1 2>&1 | grep --line-buffered -v -i "$F" >> $O
SLOT=1 DSN=SParC RUNS=$RS $PY $D/slot7dev.py e318d_plan1 2>&1 | grep --line-buffered -v -i "$F" >> $O
SLOT=1 TMO=1200 $PY $D/slot7.py cosql e326t_plan1 2>&1 | grep --line-buffered -v -i "$F" >> $O
SLOT=1 DSN=CoSQL RUNS=$CG $PY $D/slot7dev.py e318c_plan1 2>&1 | grep --line-buffered -v -i "$F" >> $O
echo 全部完成 >> $O
