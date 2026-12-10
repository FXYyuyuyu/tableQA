#!/bin/bash
# e268 现役最优版(R2_PREC=1、候选缓存 chan_eval_r2p.json、参照 = e268)。用法:deploy_r2p.sh <M 标签> <服务名> —— 新基座模型上跑完整部署(同步共识池 + 两遍路由部署栈 + EM6)与裸模型基线,出官方六指标
cd /data/fxy/workspace/text2sql-multiturn-GPT
export R2_PREC=1; CJ=src/experiments/e268_value_audit/chan_eval_r2p.json
M=$1; NAME=$2; E=src/experiments/e256_scale; D=$E/$M; mkdir -p $D
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112; mkdir -p $OUT
CH=(e215d_e055fp_lessonfirst e139_plan2 e139_edit e224d_e170_fix e139_e005 e179d_opfirst_a7 e142_chainrw_bankv2 e224d_compedit_fix)
$PY $E/make_cfgs.py $M $NAME > $D/cfgs.txt
BASE_URL_BARE=${SINGLE_PORT:-8017}
# 裸模型基线(think,无任何机制)
sed "s/^run_name: .*/run_name: ${M}_bare/; s/^model: .*/model: $NAME/" src/experiments/e140_deterministic_route/e140_bare.yaml > $D/bare.yaml
[ -n "$SKIP_GEN$SKIP_BARE" ] || ($PY -m mtsql --config $D/bare.yaml > $D/run_bare.log 2>&1; echo "完成 裸基线 $(date +%m-%d_%H:%M)") &
PR=""; for i in 0 1 2 3 4 5 6 7; do PR="$PR,$i=${M}_${CH[$i]}"; done
[ -n "$SKIP_GEN" ] || $PY src/experiments/e237_sync_consensus/sync_consensus.py dev --mode replace --min_votes 5 --pool_replace "${PR#,}" --tag ${M}s5 --force --workers 12 > $D/run_sync.log 2>&1
echo "完成 同步共识池 $(date +%m-%d_%H:%M)"
for i in 0 1 2 3 4 5 6 7; do n=$(wc -l < src/runs/${M}s5_${M}_${CH[$i]}/traces.jsonl 2>/dev/null || echo 0); [ "$n" -eq 1203 ] || { echo "轨迹不完整:${CH[$i]} $n/1203,停止"; exit 1; }; done
wait
X=""; for i in 0 1 2 3 4 5 6 7; do r=${M}s5_${M}_${CH[$i]}; X="$X,$i=$r"
  python3 -c "import json,sys; sys.exit(0 if '$r' in json.load(open('$CJ')) else 1)" || CHAN_OUT=$CJ $PY src/experiments/reserve_pool/chan_eval.py src/runs/$r > /dev/null 2>&1; done
X=${X#,}
stack() { ROUTE_SRC=$1 ROUTE_DET_PATH=$2 TAG=$3 $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json $CJ --x "$X" > $D/stack_$3.log 2>&1; cp $OUT/pred_$3_X.sql $D/; }
exec 9>/data/fxy/.chan_eval.lock; flock 9
stack none "" ${M}p1
echo "完成 部署栈第 1 遍(无路由) $(date +%m-%d_%H:%M)"
NO_PROXY=127.0.0.1 $PY src/experiments/e140_deterministic_route/gen_routed_det.py --out src/runs/${M}_route --commit $D/pred_${M}p1_X.sql --model $NAME --base-url http://127.0.0.1:8017/v1 > $D/run_route.log 2>&1
stack det src/runs/${M}_route/traces.jsonl ${M}p2
flock -u 9
echo "完成 部署栈第 2 遍(路由) $(date +%m-%d_%H:%M)"
for p in p1 p2; do INPRED=$D/pred_${M}${p}_X.sql W4=1 W5=1 W5B=1 W6=1 $PY src/experiments/e242_first_em/em_rewrite.py dev $D/pred_${M}${p}_em6.sql > /dev/null 2>&1; done
B=src/experiments/e268_value_audit/pred_e268_em6.sql
{ for p in p1 p2; do echo "=== $M $p(+EM6;A = 8B 现役最优 e268 作参照)"; $PY src/experiments/e160_shape_values/compare_h1.py $B $D/pred_${M}${p}_em6.sql ${M}$p 2>&1 | grep -v "Warning\|it/s" | head -4; done
  echo "=== 单链(chan_eval TS)"; python3 -c "
import json; C=json.load(open('$CJ'))
for r in '$X'.split(','):
    n=r.split('=')[1]; d=C[n]; ts=d['ts']; print(f'  {n:<52} {100*sum(map(int,ts.values()))/len(ts):.2f}')"
  echo "=== 裸基线"; grep -i "metrics\|QM\|IM" $D/run_bare.log | tail -3; } > $D/result.log
echo "=== 全部完成 $(date +%m-%d_%H:%M)"
