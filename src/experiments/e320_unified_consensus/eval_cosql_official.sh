#!/bin/bash
# e320 CoSQL 正式栈补评(10-28 首次 compare_h1 在高负载下极慢并被误杀);顺序执行，单进程官方评测 + compare_h1 内 16 进程 TS(已有 pred 均可正常执行)
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
export DS=cosql CACHE=src/experiments/e220_cosql/cache_cosql.jsonl
U=src/experiments/e320_unified_consensus; FN=$E/pred_e316cns_em.sql; FZ=$E/pred_e316cfz_em.sql
{ echo "######## CoSQL 正式栈。A = 不同步·带门控(冻结)"
  echo "=== 统一共识(撤全部答案)"; cmp6 $FN $U/pred_e320csf_em.sql c4; imb $FN $U/pred_e320csf_em.sql "统一 full vs 不同步带门控"
  echo "--- 统一 full 对 同步·带门控"; cmp6 $FZ $U/pred_e320csf_em.sql c4b
  echo "=== 统一共识(只撤上一轮 SQL)"; cmp6 $FN $U/pred_e320css_em.sql c5; imb $FN $U/pred_e320css_em.sql "统一 sql vs 不同步带门控"
  echo "--- 统一 sql 对 同步·带门控"; cmp6 $FZ $U/pred_e320css_em.sql c5b
  echo "完成 $(date +%m-%d_%H:%M)"
} > $U/result_cosql_official.log 2>&1
