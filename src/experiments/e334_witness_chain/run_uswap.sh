#!/bin/bash
# e334:统一配置池(e320 统一 sql)上的留一 / plain 换槽 —— SParC dev(e320ds_s)、SParC train(e320ts_s);对照现役 e313b 池结果(dswap_sparc.log / spswap.log)。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8
D=src/experiments/e334_witness_chain; F='warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$'
RD=$(echo e316r_e215d_e055fp_lessonfirst,e316r_e139_plan2,e316r_e139_edit,e316r_e224d_e170_fix,e316r_e139_e005,e313d_p5,e316r_e142_chainrw_bankv2,e312d_p7 | tr ',' '\n' | sed 's/^/e320ds_s_/' | paste -sd,)
RT=$(echo e216_e055fp_firstA,e147_plan2,e147_edit,e170_shapefirst_vhfollow,e147_e005,e318t_a7ng,e147_chainrw_v2,e147_compedit | tr ',' '\n' | sed 's/^/e320ts_s_/' | paste -sd,)
DSN=SParC RUNS=$RD $PY $D/dswap.py e334sdev_plain 2>&1 | grep -v -i "$F" > $D/uswap_sparc_dev.log
RUNS=$RT TAG=e334u320ts $PY $D/spswap.py e334str_plain 2>&1 | grep -v -i "$F" > $D/uswap_sparc_train.log
echo DONE >> $D/uswap_sparc_train.log
