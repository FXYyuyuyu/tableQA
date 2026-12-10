#!/bin/bash
# e334 步骤 18:去附加物池(当前代码 + 门控 + 无路由)槽 7 = plain(独立运行，未同步)正式栈静态六指标;对选择端去槽 7。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8
D=src/experiments/e334_witness_chain
RS=$(echo e215d_e055fp_lessonfirst e139_plan2 e139_edit e224d_e170_fix e139_e005 e179d_opfirst_a7 e142_chainrw_bankv2 | tr ' ' '\n' | sed 's/^/e316rs_e316r_/' | paste -sd,)
CG=$(echo e055fp_lesson plan2 edit e170fix e005 a7 chainrw | tr ' ' '\n' | sed 's/^/e316cs_e316c_/' | paste -sd,)
bash $D/formal.sh e334spl sparc $RS,e334sdev_plain none "" $D/pred_e334rs_d7_em.sql
bash $D/formal.sh e334cpl cosql $CG,e334c_plain none "" $D/pred_e334cg_d7_em.sql
echo "全部完成 $(date +%m-%d_%H:%M)" >> $D/run_plain_formal.log
