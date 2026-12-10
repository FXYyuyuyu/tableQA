#!/bin/bash
# e316 P3:dev 各共享变体走正式部署栈(含路由),对不同步池(e316ns)与冻结配置(e313b)比较
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
NS=$E/pred_e316ns_em.sql
{ for v in e316d0 e316d3 e316d4 e316d6 e316d7 e316db e316ds; do
    R=$(echo $RN | tr ',' '\n' | sed "s/^/${v}_/" | paste -sd,)
    ok=1; for r in $(echo $R | tr ',' '\n'); do [ "$(wc -l < src/runs/$r/traces.jsonl 2>/dev/null || echo 0)" -ge 1203 ] || ok=0; done
    [ $ok = 1 ] || { echo "=== $v 轨迹不完整,跳过"; continue; }
    deploy ${v}p "$R" det
    echo "=== $v 对 不同步池(A = 不同步)"; cmp6 $NS $E/pred_${v}p_em.sql ${v}_ns; imb $NS $E/pred_${v}p_em.sql "$v vs 不同步"
    echo "--- $v 对 冻结(A = 冻结)"; cmp6 $B $E/pred_${v}p_em.sql ${v}_fz
  done; } > $E/result_p3_dev.log 2>&1
