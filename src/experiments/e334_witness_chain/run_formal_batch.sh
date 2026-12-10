#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT; D=src/experiments/e334_witness_chain
US=$(echo e316r_e215d_e055fp_lessonfirst,e316r_e139_plan2,e316r_e139_edit,e316r_e224d_e170_fix,e316r_e139_e005,e313d_p5,e316r_e142_chainrw_bankv2,e312d_p7 | tr ',' '\n' | sed 's/^/e320ds_s_/' | paste -sd,)
RS=e313b_e215d_e055fp_lessonfirst,e313b_e139_plan2,e313b_e139_edit,e313b_e224d_e170_fix,e313b_e139_e005,e313b_e179d_opfirst_a7,e313b_e142_chainrw_bankv2,e313b_e312d_p7
CU=$(echo e316c_e055fp_lesson,e316c_plan2,e316c_edit,e316c_e170fix,e316c_e005,e318c_a7ng,e316c_chainrw,e316c_compedit | tr ',' '\n' | sed 's/^/e320cs_s_/' | paste -sd,)
bash $D/formal.sh e334su_rt sparc $US det "" $D/pred_e334su_em.sql
bash $D/formal.sh e334sr0 sparc $RS none
bash $D/formal.sh e334su_d7 sparc $US none 7 $D/pred_e334su_em.sql
bash $D/formal.sh e334sr_d7 sparc $RS det 7
bash $D/formal.sh e334cu_d7 cosql $CU none 7
echo 全部完成 >> $D/formal.log
