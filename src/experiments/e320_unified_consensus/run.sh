#!/bin/bash
# e320 统一共识状态策略(用户 10-28):8 链统一 —— 上一轮强多数(≥5 票)且本链偏离 → 上一轮 SQL 换成多数;未换且本链上一轮答案的其余链支持 < 2 → 撤掉上一轮答案独立重推(full)/ 只撤上一轮 SQL(sql);
# A7 私有门控去掉(e313d_p5 / e318t_a7ng / e318c_a7ng)。预注册判据:三处 IM-TS 均 ≥ "不同步·带门控" 且 ≥ "同步·带门控" ⇒ 共识机制吃掉门控收益,作 C2。
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
U=src/experiments/e320_unified_consensus; L=$U/run.log; S=src/experiments/e237_sync_consensus/sync_consensus.py
echo "e320 开始 $(date +%m-%d_%H:%M)" >> $L
DNG="0=e316r_e215d_e055fp_lessonfirst,1=e316r_e139_plan2,2=e316r_e139_edit,3=e316r_e224d_e170_fix,4=e316r_e139_e005,5=e313d_p5,6=e316r_e142_chainrw_bankv2,7=e312d_p7"
CNG="0=e316c_e055fp_lesson,1=e316c_plan2,2=e316c_edit,3=e316c_e170fix,4=e316c_e005,5=e318c_a7ng,6=e316c_chainrw,7=e316c_compedit"
u() { $PY $S $1 --mode replace --min_votes 5 --withhold_theta 2 --withhold_mode $2 --tag $3 --pool_replace "$4" > $U/sync_$3.log 2>&1; echo "完成 $3 $(date +%m-%d_%H:%M)" >> $L; }
( u dev full e320ds_f "$DNG"; u train full e320ts_f "5=e318t_a7ng"; u dev full e320cs_f "$CNG" ) & a=$!
( u dev sql e320ds_s "$DNG"; u train sql e320ts_s "5=e318t_a7ng"; u dev sql e320cs_s "$CNG" ) & b=$!
wait $a $b
until grep -q "e319 完成" src/experiments/e319_cosql_resources/run.log; do sleep 120; done
bash $U/eval.sh > $U/eval.log 2>&1
echo "e320 完成 $(date +%m-%d_%H:%M)" >> $L
