#!/bin/bash
# e316 P0c(setsid nohup;等 P0b 完成):若当前代码重跑与原运行 SQL 不全同(早期核对:plan2 只有 77.5% 相同,原因 = e256 解析去掉 SQL 行末分号 → 历史文本变化 → 追问轮分叉),
# 用当前代码重建 SParC 冻结基线:7 条重跑链 + e312d_p7(10-24 当前代码)→ 同步 τ=5 → 正式部署栈(含旧路由 / 无路由)→ 对 e313b 比较。配置不变,只换代码版本。
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
until grep -q "P0b 完成" $E/run.log; do sleep 120; done
grep -q "沿用 e313b" $E/rerun_identity.log && { echo "P0c 不需要(重跑 SQL 全同)$(date +%m-%d_%H:%M)" >> $E/run.log; exit 0; }
echo "P0c SParC 重建基线 开始 $(date +%m-%d_%H:%M)" >> $E/run.log
CH=(e215d_e055fp_lessonfirst e139_plan2 e139_edit e224d_e170_fix e139_e005 e179d_opfirst_a7 e142_chainrw_bankv2)
POOL=""; i=0; for c in ${CH[@]}; do POOL="$POOL,$i=e316r_$c"; i=$((i+1)); done; POOL="${POOL#,},7=e312d_p7"
$PY src/experiments/e237_sync_consensus/sync_consensus.py dev --mode replace --tag e316rs --min_votes 5 --pool_replace "$POOL" > $E/rebase_sync.log 2>&1
RRN=""; RRS=""; for c in ${CH[@]}; do RRN="$RRN,e316r_$c"; RRS="$RRS,e316rs_e316r_$c"; done; RRN="${RRN#,},e312d_p7"; RRS="${RRS#,},e316rs_e312d_p7"
deploy e316rbs "$RRS" det; deploy e316rbsn "$RRS" none; deploy e316rbn "$RRN" det; deploy e316rbnn "$RRN" none
{ echo "=== 重建基线(同步、旧路由)对 e313b(A = e313b)"; cmp6 $B $E/pred_e316rbs_em.sql rb_vs_fz; imb $B $E/pred_e316rbs_em.sql "重建 vs e313b"
  echo "=== 重建基线(同步、无路由)对 e313b 无路由(A = e316nr)"; cmp6 $E/pred_e316nr_em.sql $E/pred_e316rbsn_em.sql rbn_vs_nr
  echo "=== 重建基线:同步 对 不同步(旧路由)"; cmp6 $E/pred_e316rbn_em.sql $E/pred_e316rbs_em.sql rb_c2; imb $E/pred_e316rbn_em.sql $E/pred_e316rbs_em.sql "重建 同步 vs 不同步"
  echo "=== 重建基线:同步 对 不同步(无路由)"; cmp6 $E/pred_e316rbnn_em.sql $E/pred_e316rbsn_em.sql rbn_c2; imb $E/pred_e316rbnn_em.sql $E/pred_e316rbsn_em.sql "重建 同步 vs 不同步(无路由)"
  echo "Rose-SQL 8B SParC:QM-EM 65.75 / QM-EX 78.72 / QM-TS 72.73 / IM-EM 50.00 / IM-EX 62.56 / IM-TS 55.21"
} > $E/result_rebase.log 2>&1
echo "完成 P0c SParC 重建基线 $(date +%m-%d_%H:%M)" >> $E/run.log
