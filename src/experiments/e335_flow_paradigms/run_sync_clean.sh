#!/bin/bash
# e335(用户 11-03 第 3 点):同步干净对照。同一组 8 链(e316 现代码，槽 7 = p7 / compedit),正式栈、无路由;同步 = e316rs_/e316cs_,不同步 = 对应独立运行。
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e334_witness_chain; L=src/experiments/e335_flow_paradigms/run_sync_clean.log
SU=e316r_e215d_e055fp_lessonfirst,e316r_e139_plan2,e316r_e139_edit,e316r_e224d_e170_fix,e316r_e139_e005,e316r_e179d_opfirst_a7,e316r_e142_chainrw_bankv2,e312d_p7
SS=$(echo $SU | tr ',' '\n' | sed 's/^/e316rs_/' | paste -sd,)
CU=$(echo e055fp_lesson plan2 edit e170fix e005 a7 chainrw compedit | tr ' ' '\n' | sed 's/^/e316c_/' | paste -sd,)
CS=$(echo $CU | tr ',' '\n' | sed 's/^/e316cs_/' | paste -sd,)
echo "开始 $(date +%m-%d_%H:%M)" >> $L
bash $D/formal.sh e335un_s sparc $SU none
bash $D/formal.sh e335sy_s sparc $SS none "" $D/pred_e335un_s_em.sql
bash $D/formal.sh e335un_c cosql $CU none
bash $D/formal.sh e335sy_c cosql $CS none "" $D/pred_e335un_c_em.sql
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
