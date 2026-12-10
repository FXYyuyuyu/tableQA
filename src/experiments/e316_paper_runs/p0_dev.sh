#!/bin/bash
# e316 P0(零 GPU):冻结配置 dev 正式部署栈的变体 —— 回归 / 不同步池 / 去路由 / 评测协议三列与惯例规则逐项
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
echo "P0 dev 开始 $(date +%m-%d_%H:%M)" >> $E/run.log
deploy e316fz "$RS" det          # 回归:应与 e313b 正式提交逐字相同
deploy e316ns "$RN" det          # 不同步池(8 条独立运行)
deploy e316nr "$RS" none         # 同步池,去否定轮路由
deploy e316nsnr "$RN" none       # 不同步池,去路由(与 SC@8 同栈对照)
A=$E/em_rewrite_abl.py; X1=$E/pred_e316fz_X.sql; X0=$E/pred_e316fz_S.sql
env INPRED=$X1 NO_H1B=1 NO_BASE=1 $PY $A dev $E/pred_pr_raw.sql > /dev/null 2>&1           # 原始(只有 e286 稳健代表)
env INPRED=$X1 NO_H1B=1 $EQ $PY $A dev $E/pred_pr_eq.sql > /dev/null 2>&1                   # + 原库结果不变改写(W1/W2 + W4–W12、W15)
env INPRED=$X1 $EQ W13=1 $PY $A dev $E/pred_pr_full.sql > /dev/null 2>&1                    # + 惯例规则(H1b、W13)= 完整
env INPRED=$X1 NO_H1B=1 $EQ W13=1 $PY $A dev $E/pred_pr_noh1b.sql > /dev/null 2>&1          # 完整 − H1b
env INPRED=$X1 $EQ $PY $A dev $E/pred_pr_now13.sql > /dev/null 2>&1                         # 完整 − W13
env INPRED=$X0 $EQ W13=1 $PY $A dev $E/pred_pr_no286.sql > /dev/null 2>&1                   # 完整 − e286 稳健代表
env INPRED=$X0 NO_H1B=1 NO_BASE=1 $PY $A dev $E/pred_pr_core.sql > /dev/null 2>&1           # 选择核心(无任何写法后处理)
{ echo "=== 回归:我方 deploy 复现 e313b(应 0 轮改变)"; cmp6 $B $E/pred_e316fz_em.sql fz
  cmp -s $E/pred_e316fz_em.sql $B && echo "  逐字相同" || echo "  !!! 与 e313b 不同"
  cmp -s $E/pred_pr_full.sql $E/pred_e316fz_em.sql && echo "  em_rewrite_abl 无开关 = 原脚本(逐字相同)" || echo "  !!! em_rewrite_abl 与原脚本不同"
  echo "=== C2:同步 对 不同步(含路由;A = 不同步)"; cmp6 $E/pred_e316ns_em.sql $B ns_to_sync; imb $E/pred_e316ns_em.sql $B "同步 vs 不同步(含路由)"
  echo "=== 去路由(A = 冻结)"; cmp6 $B $E/pred_e316nr_em.sql no_route; imb $B $E/pred_e316nr_em.sql "去路由 vs 冻结"
  echo "=== C2:同步 对 不同步(无路由;A = 不同步)"; cmp6 $E/pred_e316nsnr_em.sql $E/pred_e316nr_em.sql nsnr_to_nr; imb $E/pred_e316nsnr_em.sql $E/pred_e316nr_em.sql "同步 vs 不同步(无路由)"
  for f in core raw eq full noh1b now13 no286; do echo "=== 协议 $f(A = 冻结完整)"; cmp6 $B $E/pred_pr_$f.sql pr_$f; done
} > $E/result_p0_dev.log 2>&1
echo "P0 dev 完成 $(date +%m-%d_%H:%M)" >> $E/run.log
