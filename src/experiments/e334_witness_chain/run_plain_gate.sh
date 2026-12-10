#!/bin/bash
# e334:无附加物(当前代码、无路由、门控同步)池上 plain 入槽 7 —— dev 静态换槽(对空槽 / 对原 8 链)
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8
D=src/experiments/e334_witness_chain; F='warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$'
RS=$(echo e215d_e055fp_lessonfirst e139_plan2 e139_edit e224d_e170_fix e139_e005 e179d_opfirst_a7 e142_chainrw_bankv2 | tr ' ' '\n' | sed 's/^/e316rs_e316r_/' | paste -sd,),e316rs_e312d_p7
CG=$(echo e055fp_lesson plan2 edit e170fix e005 a7 chainrw compedit | tr ' ' '\n' | sed 's/^/e316cs_e316c_/' | paste -sd,)
DSN=SParC RUNS=$RS $PY $D/slot7dev.py e334sdev_plain 2>&1 | grep -v -i "$F" > $D/slot7_sparc_dev.log
DSN=CoSQL RUNS=$CG $PY $D/slot7dev.py e334c_plain 2>&1 | grep -v -i "$F" > $D/slot7_cosql_dev.log
echo DONE >> $D/slot7_cosql_dev.log
