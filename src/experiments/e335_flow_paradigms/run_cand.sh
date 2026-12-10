#!/bin/bash
# e335(用户 11-03 第 1 点):槽 7 候选普查。底池 = 不同步、槽 1 plan1 的 7 链;四划分(SParC/CoSQL × train 镜像/dev)静态换槽，对空槽。
# 候选 = 四划分都有独立运行、且不与现有 7 链同范式的:compedit / stcomp / plain(qfirst)/ linkfirst / subgoal / delta(开 think)。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8
D=src/experiments/e334_witness_chain; O=src/experiments/e335_flow_paradigms/cand.log; F='warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$'
ST=e216_e055fp_firstA,e318t_plan1,e147_edit,e170_shapefirst_vhfollow,e147_e005,e179_opfirst_a7,e147_chainrw_v2,e147_compedit
CT=$(echo e055fp_lesson plan1 edit e170fix e005 a7ng chainrw compedit | tr ' ' '\n' | sed 's/^/e326t_/' | paste -sd,)
SD=e316r_e215d_e055fp_lessonfirst,e318d_plan1,e316r_e139_edit,e316r_e224d_e170_fix,e316r_e139_e005,e316r_e179d_opfirst_a7,e316r_e142_chainrw_bankv2,e312d_p7
CD=e316c_e055fp_lesson,e318c_plan1,e316c_edit,e316c_e170fix,e316c_e005,e316c_a7,e316c_chainrw,e316c_compedit
echo "开始 $(date +%m-%d_%H:%M)" >> $O
RUNS=$ST BTAG=e335u_st TMO=1500 $PY $D/slot7.py sparc e201_stcomp e334str_plain e335s_linkfirst_th e335s_subgoal_th e335s_delta_th 2>&1 | grep --line-buffered -v -i "$F" | sed 's/^/[SParC train] /' >> $O
RUNS=$CT BTAG=e335u_ct TMO=1500 $PY $D/slot7.py cosql e334t_stcomp e327t_plain e335t_linkfirst_th e335t_subgoal_th e335t_delta_th 2>&1 | grep --line-buffered -v -i "$F" | sed 's/^/[CoSQL train] /' >> $O
DSN=SParC RUNS=$SD $PY $D/slot7dev.py e201d_stcomp e334sdev_plain 2>&1 | grep --line-buffered -v -i "$F" | sed 's/^/[SParC dev] /' >> $O
DSN=CoSQL RUNS=$CD $PY $D/slot7dev.py e334c_stcomp e334c_plain 2>&1 | grep --line-buffered -v -i "$F" | sed 's/^/[CoSQL dev] /' >> $O
echo "全部完成 $(date +%m-%d_%H:%M)" >> $O
