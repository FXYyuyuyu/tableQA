#!/bin/bash
# e316 P2 评估:CoSQL dev 正式部署栈(不剪枝、无路由;R2_PREC;e286 稳健代表;写法改写链 + H1b),同步 vs 不同步,对 Rose-SQL 8B CoSQL 行
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e316_paper_runs; C=src/experiments/e220_cosql; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
export PYTHONPATH=src:. NO_PRUNE=1 R2_PREC=1 DS=cosql CACHE=$C/cache_cosql.jsonl
EQ="W4=1 W5=1 W5B=1 W6=1 W7=1 W9=1 W11=1 W12=1 W15=1"
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
CJ=$E/chan_eval_cosql_r2p.json
RN=e316c_e055fp_lesson,e316c_plan2,e316c_edit,e316c_e170fix,e316c_e005,e316c_a7,e316c_chainrw,e316c_compedit   # P2b:全部当前引擎重跑
RS=$(echo $RN | tr ',' '\n' | sed 's/^/e316cs_/' | paste -sd,)
cdeploy() {
  local T=$1 R=$2
  local X=$(echo "$R" | tr ',' '\n' | awk '{printf "%s%d=%s", (NR>1?",":""), NR-1, $0}')
  ( exec 9>/data/fxy/.chan_eval.lock; flock 9
    for r in $(echo "$R" | tr ',' '\n'); do
      { [ -f $CJ ] && python3 -c "import json,sys; sys.exit(0 if '$r' in json.load(open('$CJ')) else 1)"; } || CHAN_OUT=$CJ $PY src/experiments/reserve_pool/chan_eval.py src/runs/$r > /dev/null 2>&1
    done
    mkdir -p $OUT
    ROUTE_SRC=det TAG=$T $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json $CJ --x "$X" > $E/stack_$T.log 2>&1   # CoSQL 的路由表各键均为空(det = 无路由)
    cp $OUT/pred_${T}_X.sql $E/pred_${T}_S.sql )
  ROUTE_PATH=$E/empty_route.jsonl RUNS=$R CACHE_TAG=$T XPRED=$E/pred_${T}_S.sql OUTPRED=$E/pred_${T}_X.sql $PY $E/deploy_any.py 2>&1 | grep -v -i "warn\|AST v" > $E/deploy_$T.log
  env INPRED=$E/pred_${T}_X.sql $EQ W13=1 $PY $E/em_rewrite_abl.py dev $E/pred_${T}_em.sql > /dev/null 2>&1
  env INPRED=$E/pred_${T}_S.sql NO_H1B=1 NO_BASE=1 $PY $E/em_rewrite_abl.py dev $E/pred_${T}_core.sql > /dev/null 2>&1   # 选择核心(无写法后处理)
}
for r in $(echo "$RN,$RS" | tr ',' '\n'); do n=$(wc -l < src/runs/$r/traces.jsonl 2>/dev/null || echo 0); [ "$n" -ge 1007 ] || { echo "轨迹不完整:$r $n/1007,停止"; exit 1; }; done
cdeploy e316cns "$RN"
cdeploy e316cfz "$RS"
cmp6() { $PY src/experiments/e160_shape_values/compare_h1.py $1 $2 $3 2>&1 | grep -v "Warning\|it/s" | head -8; }
imb() { $PY src/experiments/e182_e170_a7/im_boot.py $1 $2 "$3" 2>&1 | grep -v -i warn; }
{ echo "=== CoSQL 冻结配置:同步 对 不同步(A = 不同步)"; cmp6 $E/pred_e316cns_em.sql $E/pred_e316cfz_em.sql c_sync; imb $E/pred_e316cns_em.sql $E/pred_e316cfz_em.sql "CoSQL 同步 vs 不同步"
  echo "=== 选择核心(无写法后处理):同步 对 不同步"; cmp6 $E/pred_e316cns_core.sql $E/pred_e316cfz_core.sql c_sync_core
  echo "=== 写法后处理的作用(同步池;A = 选择核心)"; cmp6 $E/pred_e316cfz_core.sql $E/pred_e316cfz_em.sql c_post
  echo "Rose-SQL 8B CoSQL(论文表 1):QM-EM 63.16 / QM-EX 74.48 / QM-TS 68.62 / IM-EM 36.18 / IM-EX 50.85 / IM-TS 41.30"
  echo "预注册判据:同步 − 不同步 IM-TS ≥ +0.5 且整段 赢 > 输 ⇒ C2 作标题;否则标题改 C1 + C3"
} > $E/result_cosql.log 2>&1
