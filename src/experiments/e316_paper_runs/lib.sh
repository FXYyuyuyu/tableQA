#!/bin/bash
# e316 公用:dev 正式部署栈(不剪枝)= chan_eval → multiswap_det(R1/R2/R4、投票、空结果回退、stage2、路由可选)→ e286 稳健子簇写法多数 → 写法改写链 + H1b
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e316_paper_runs; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
export PYTHONPATH=src:. NO_PRUNE=1 R2_PREC=1
EQ="W4=1 W5=1 W5B=1 W6=1 W7=1 W9=1 W11=1 W12=1 W15=1"          # 原库结果不变的改写(W13 / H1b 会改变结果,另列)
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112   # multiswap_det 写死的输出目录
CJ=src/experiments/e268_value_audit/chan_eval_r2p.json
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
RS=e313b_e215d_e055fp_lessonfirst,e313b_e139_plan2,e313b_e139_edit,e313b_e224d_e170_fix,e313b_e139_e005,e313b_e179d_opfirst_a7,e313b_e142_chainrw_bankv2,e313b_e312d_p7
RN=e215d_e055fp_lessonfirst,e139_plan2,e139_edit,e224d_e170_fix,e139_e005,e179d_opfirst_a7,e142_chainrw_bankv2,e312d_p7
B=src/experiments/e313_frozen/pred_e313b_em.sql                 # 冻结配置正式提交(同步、含路由、全部后处理)

# deploy <标签> <8 个运行名,逗号分隔> <路由 det|none> → $E/pred_<标签>_{S,X,em}.sql(S = 部署栈输出,X = e286 后,em = 最终提交)
deploy() {
  local T=$1 R=$2 RT=$3
  local X=$(echo "$R" | tr ',' '\n' | awk '{printf "%s%d=%s", (NR>1?",":""), NR-1, $0}')
  ( exec 9>/data/fxy/.chan_eval.lock; flock 9
    for r in $(echo "$R" | tr ',' '\n'); do
      python3 -c "import json,sys; sys.exit(0 if '$r' in json.load(open('$CJ')) else 1)" || CHAN_OUT=$CJ $PY src/experiments/reserve_pool/chan_eval.py src/runs/$r > /dev/null 2>&1
    done
    mkdir -p $OUT
    ROUTE_SRC=$RT TAG=$T $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json $CJ --x "$X" --y "$Y" > $E/stack_$T.log 2>&1
    cp $OUT/pred_${T}_X.sql $E/pred_${T}_S.sql )
  local RP=src/runs/e140_route_det/traces.jsonl; [ "$RT" = none ] && RP=$E/empty_route.jsonl
  ROUTE_PATH=$RP RUNS=$R CACHE_TAG=$T XPRED=$E/pred_${T}_S.sql OUTPRED=$E/pred_${T}_X.sql $PY src/experiments/e286_em_select/deploy.py 2>&1 | grep -v -i "warn\|AST v" > $E/deploy_$T.log
  env INPRED=$E/pred_${T}_X.sql $EQ W13=1 $PY src/experiments/e242_first_em/em_rewrite.py dev $E/pred_${T}_em.sql > /dev/null 2>&1
}
cmp6() { $PY src/experiments/e160_shape_values/compare_h1.py $1 $2 $3 2>&1 | grep -v "Warning\|it/s" | head -8; }    # A B 名 → 六指标与 B−A
imb() { $PY src/experiments/e182_e170_a7/im_boot.py $1 $2 "$3" 2>&1 | grep -v -i warn; }                          # A B 说明 → 整段 bootstrap(B 对 A)
