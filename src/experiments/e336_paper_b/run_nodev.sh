#!/bin/bash
# e336:部署 7 链在"关闭依据 dev 错例加入的选择规则"(UNCAST / UGROUND / NOJ2 / IXPREF)下的正式栈,对照部署完整提交。顺序执行。
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e334_witness_chain; O=src/experiments/e336_paper_b; L=$O/run_nodev.log
echo "开始 $(date +%m-%d_%H:%M)" >> $L
bash $O/formal_nodev.sh e336nd_s sparc e316r_e215d_e055fp_lessonfirst,e318d_plan1,e316r_e139_edit,e316r_e224d_e170_fix,e316r_e139_e005,e313d_p5,e316r_e142_chainrw_bankv2,e335sd_delta_th none 7 $D/pred_e335ng_s_em.sql
bash $O/formal_nodev.sh e336nd_c cosql e316c_e055fp_lesson,e318c_plan1,e316c_edit,e316c_e170fix,e316c_e005,e318c_a7ng,e316c_chainrw,e335cd_delta_th none 7 $D/pred_e335ng_c_em.sql
cp $D/result_e336nd_s.log $D/result_e336nd_c.log $O/
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
