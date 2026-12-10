#!/bin/bash
# e335(用户 11-03):部署 7 链池槽 5 换去门控 A7(SParC e313d_p5 / CoSQL e318c_a7ng,与带门控版只差 opfirst_gate_pool),正式栈六指标，对带门控 7 链(e335f*_none)。
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e334_witness_chain; L=src/experiments/e335_flow_paradigms/run_formal_ng.log
echo "开始 $(date +%m-%d_%H:%M)" >> $L
bash $D/formal.sh e335ng_s sparc e316r_e215d_e055fp_lessonfirst,e318d_plan1,e316r_e139_edit,e316r_e224d_e170_fix,e316r_e139_e005,e313d_p5,e316r_e142_chainrw_bankv2,e335sd_delta_th none 7 $D/pred_e335fs_none_em.sql
bash $D/formal.sh e335ng_c cosql e316c_e055fp_lesson,e318c_plan1,e316c_edit,e316c_e170fix,e316c_e005,e318c_a7ng,e316c_chainrw,e335cd_delta_th none 7 $D/pred_e335fc_none_em.sql
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
