#!/bin/bash
# e321 修复写回历史(用户 10-28 问"进入历史的 SQL 是修复后的还是原来的"):现状 = 原始链 SQL(修复只在选答案时用)。
# 本实验:每个追问轮开始前，把各链上一轮 SQL 经部署栈同一套 R1/R2(R2_PREC)/R4 修复后永久写回本链历史的 SQL 行(改动且可执行才写),再做统一共识(强多数替换 + 只撤 SQL,θ=2)。
# 对照 = e320 *_s(唯一差别是写回)。e317 写回面上限:IM ≤ 0.24 / 0.71 / 2.39 pp(train / dev / CoSQL)。
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
W=src/experiments/e321_repair_writeback; L=$W/run.log; S=src/experiments/e237_sync_consensus/sync_consensus.py
echo "e321 开始 $(date +%m-%d_%H:%M)" >> $L
DNG="0=e316r_e215d_e055fp_lessonfirst,1=e316r_e139_plan2,2=e316r_e139_edit,3=e316r_e224d_e170_fix,4=e316r_e139_e005,5=e313d_p5,6=e316r_e142_chainrw_bankv2,7=e312d_p7"
CNG="0=e316c_e055fp_lesson,1=e316c_plan2,2=e316c_edit,3=e316c_e170fix,4=e316c_e005,5=e318c_a7ng,6=e316c_chainrw,7=e316c_compedit"
u() { $PY $S $1 --mode replace --min_votes 5 --withhold_theta 2 --withhold_mode sql --repair_writeback --tag $2 --pool_replace "$3" > $W/sync_$2.log 2>&1; echo "完成 $2 $(date +%m-%d_%H:%M)" >> $L; }
( u dev e321ds "$DNG"; u dev e321cs "$CNG" ) & a=$!
( u train e321ts "5=e318t_a7ng" ) & b=$!
wait $a $b
echo "e321 生成完成 $(date +%m-%d_%H:%M)" >> $L
