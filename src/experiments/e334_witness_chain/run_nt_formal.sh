#!/bin/bash
# e334 步骤 16:槽 7 = plan2 无 think(独立运行，未同步)正式栈静态估计;对选择端去槽 7。另:SParC dev 其余两条无 think 链静态换槽。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8
D=src/experiments/e334_witness_chain; F='warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$'
RS=$(echo e215d_e055fp_lessonfirst e139_plan2 e139_edit e224d_e170_fix e139_e005 e179d_opfirst_a7 e142_chainrw_bankv2 | tr ' ' '\n' | sed 's/^/e316rs_e316r_/' | paste -sd,)
CG=$(echo e055fp_lesson plan2 edit e170fix e005 a7 chainrw | tr ' ' '\n' | sed 's/^/e316cs_e316c_/' | paste -sd,)
bash $D/formal.sh e334snt sparc $RS,e302d_plan2_nt none "" $D/pred_e334rs_d7_em.sql
bash $D/formal.sh e334cnt cosql $CG,e334c_plan2nt none "" $D/pred_e334cg_d7_em.sql
DSN=SParC RUNS=$RS,e316rs_e312d_p7 $PY $D/slot7dev.py e302d_chainrw_nt e302d_a7_nt 2>&1 | grep -v -i "$F" > $D/slot7dev_sparc_nt.log
echo "全部完成 $(date +%m-%d_%H:%M)" >> $D/run_nt_formal.log
