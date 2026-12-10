#!/bin/bash
# e319 驱动(setsid nohup)。两件事:
#  (1) 用户第 1 点:CoSQL 的经验库 / 链式改写示例库(v1 做对的 + 难例反推)/ A7 成分目录与追问触发词,改由 CoSQL train 按 SParC 同一流程构建,
#      重跑 CoSQL dev 槽 0 / 槽 6 / 槽 5,对 SParC 资源版(冻结 CoSQL 池)比较;另出"CoSQL 资源 + plan 一次调用 + 去 A7 门控"池。
#  (2) 用户第 2 点:去掉 A7 门控后,同步共识能否吃掉门控的收益 —— SParC dev / train / CoSQL 各一个"去门控池"的同步运行,四格比较。
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
X=src/experiments/e319_cosql_resources; L=$X/run.log; S=src/experiments/e237_sync_consensus/sync_consensus.py
echo "e319 开始 $(date +%m-%d_%H:%M)" >> $L
NO_PROXY=localhost,127.0.0.1 $PY src/experiments/e225_follow_form/check_engine.py > $X/check_engine.log 2>&1 || { echo "引擎不一致,停止 $(date +%m-%d_%H:%M)" >> $L; exit 1; }
$PY $X/mk_cfgs.py >> $L 2>&1
# ---- 阶段 1:CoSQL train 全量 e055fp(两半)/ 改写示例库 v1 + 难例 / 去门控池同步三处 / 目录(CPU)
( $PY -m mtsql --config $X/cfg/e319t_e055fp_a.yaml > $X/run_train_a.log 2>&1; echo "完成 CoSQL train e055fp a $(date +%m-%d_%H:%M)" >> $L ) & p1=$!
( $PY -m mtsql --config $X/cfg/e319t_e055fp_b.yaml > $X/run_train_b.log 2>&1; echo "完成 CoSQL train e055fp b $(date +%m-%d_%H:%M)" >> $L ) & p2=$!
( RW_PORT=8017 $PY $X/build_rw_bank.py > $X/build_rw_bank.log 2>&1 && RW_PORT=8018 $PY $X/build_rw_bank_v2.py > $X/build_rw_bank_v2.log 2>&1
  echo "完成 改写示例库:$(tail -1 $X/build_rw_bank_v2.log) $(date +%m-%d_%H:%M)" >> $L ) & p3=$!
DNG="0=e316r_e215d_e055fp_lessonfirst,1=e316r_e139_plan2,2=e316r_e139_edit,3=e316r_e224d_e170_fix,4=e316r_e139_e005,5=e313d_p5,6=e316r_e142_chainrw_bankv2,7=e312d_p7"
CNG="0=e316c_e055fp_lesson,1=e316c_plan2,2=e316c_edit,3=e316c_e170fix,4=e316c_e005,5=e318c_a7ng,6=e316c_chainrw,7=e316c_compedit"
( $PY $S dev --mode replace --tag e319ds_ng --min_votes 5 --pool_replace "$DNG" > $X/sync_dev_ng.log 2>&1; echo "完成 去门控同步 SParC dev $(date +%m-%d_%H:%M)" >> $L
  $PY $S train --mode replace --tag e319ts_ng --min_votes 5 --pool_replace "5=e318t_a7ng" > $X/sync_train_ng.log 2>&1; echo "完成 去门控同步 train $(date +%m-%d_%H:%M)" >> $L
  $PY $S dev --mode replace --tag e319cs_ng --min_votes 5 --pool_replace "$CNG" > $X/sync_cosql_ng.log 2>&1; echo "完成 去门控同步 CoSQL $(date +%m-%d_%H:%M)" >> $L ) & p4=$!
( $PY $X/build_catalog_cosql.py > $X/build_catalog.log 2>&1 && $PY $X/build_catalog_v2_cosql.py > $X/build_catalog_v2.log 2>&1 && $PY $X/prune_triggers_cosql.py > $X/prune_triggers.log 2>&1
  echo "完成 A7 目录:$(tail -1 $X/prune_triggers.log) $(date +%m-%d_%H:%M)" >> $L ) & p5=$!
wait $p1 $p2 $p3 $p4 $p5
for f in e319t_e055fp_a e319t_e055fp_b; do n=$(wc -l < src/runs/$f/traces.jsonl 2>/dev/null || echo 0); echo "  $f $n 轮" >> $L; done
# ---- 阶段 2:经验库(答错轮做同一 v1 式反思,两服务分摊)
$PY $X/build_lesson_bank.py > $X/build_lesson_bank.log 2>&1
echo "完成 经验库:$(grep -v -i warn $X/build_lesson_bank.log | head -1);$(wc -l < $X/bank_cosql.jsonl) 条 $(date +%m-%d_%H:%M)" >> $L
for f in bank_cosql.jsonl bank_v2.jsonl catalog_cosql.json triggers_cosql.json; do [ -s $X/$f ] || { echo "缺 $f,停止 $(date +%m-%d_%H:%M)" >> $L; exit 1; }; done
# ---- 阶段 3:CoSQL dev 重跑(槽 0 经验 / 槽 6 改写库 / 槽 5 A7 去门控),再建门控池映射跑带门控 A7
r() { n=$(wc -l < src/runs/$1/traces.jsonl 2>/dev/null || echo 0); [ "$n" -ge 1007 ] || $PY -m mtsql --config $X/cfg/$1.yaml > $X/run_$1.log 2>&1; echo "完成 $1 $(date +%m-%d_%H:%M)" >> $L; }
(r e319c_e055fp_lesson) & q1=$!
(r e319c_chainrw; r e319c_a7ng) & q2=$!
wait $q1 $q2
$PY $X/poolmap.py $X/pool_map_e319.json e319c_e055fp_lesson e316c_plan2 e316c_edit e316c_e170fix e316c_e005 e319c_chainrw e316c_compedit >> $L 2>&1
r e319c_a7
# ---- 阶段 4:CoSQL 两个新池同步
P1="0=e319c_e055fp_lesson,1=e316c_plan2,2=e316c_edit,3=e316c_e170fix,4=e316c_e005,5=e319c_a7,6=e319c_chainrw,7=e316c_compedit"
P2="0=e319c_e055fp_lesson,1=e318c_plan1,2=e316c_edit,3=e316c_e170fix,4=e316c_e005,5=e319c_a7ng,6=e319c_chainrw,7=e316c_compedit"
( $PY $S dev --mode replace --tag e319cs1 --min_votes 5 --pool_replace "$P1" > $X/sync_cosql_p1.log 2>&1 ) & s1=$!
( $PY $S dev --mode replace --tag e319cs2 --min_votes 5 --pool_replace "$P2" > $X/sync_cosql_p2.log 2>&1 ) & s2=$!
wait $s1 $s2
echo "完成 CoSQL 新池同步 $(date +%m-%d_%H:%M)" >> $L
# ---- 阶段 5:评估
bash $X/eval.sh > $X/eval.log 2>&1
echo "e319 完成 $(date +%m-%d_%H:%M)" >> $L
