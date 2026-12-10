#!/bin/bash
# e316 P2c / P2d(setsid nohup;等 P0b 完成后开跑):CoSQL 上的两项诊断(冻结配置不变)
# P2c 纯范式池:去掉链内附加物(与 SParC e312 同一组差异:槽 0 无首轮经验;槽 3 无取值提示 / 答案形状 / 链内形状修正;槽 5 无链内形状修正与 A7 门控),
#     其余 5 槽同冻结;同步 τ=5;对冻结配置比较 ⇒ 附加物在 CoSQL 上的作用(SParC dev +3.0/+4.8、train 镜像近中性)。
# P2d SC@8:CoSQL 槽 0 配置(e316c_e055fp_lesson)采样 8 条独立轨迹 + 同步 ⇒ C1 在第二个数据集上是否成立。
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
C=src/experiments/e220_cosql
until grep -q "P0b 完成" $E/run.log; do sleep 120; done
echo "P2c CoSQL 纯范式池 开始 $(date +%m-%d_%H:%M)" >> $E/run.log
$PY - > $E/cosql_pure_cfgs.log 2>&1 <<'EOF'
import yaml
E = 'src/experiments/e316_paper_runs/cfg'
for src, dst, upd in (('cosql_e055fp_lesson', 'cosql_p0', dict(lesson_bank='')),
                      ('cosql_e170fix', 'cosql_p3', dict(value_hints=False, answer_shape=False, chain_shape_fix=False)),
                      ('cosql_a7', 'cosql_p5', dict(chain_shape_fix=False, opfirst_gate_pool=''))):
    c = yaml.safe_load(open(f'{E}/{src}.yaml', encoding='utf-8')); c.update(upd, run_name='e316c_' + dst.split('_')[1])
    yaml.safe_dump(c, open(f'{E}/{dst}.yaml', 'w', encoding='utf-8'), allow_unicode=True, sort_keys=False); print(dst, c['run_name'], upd)
EOF
r() { [ "$(wc -l < src/runs/e316c_$1/traces.jsonl 2>/dev/null || echo 0)" -ge 1007 ] || $PY -m mtsql --config $E/cfg/cosql_$1.yaml > $E/cosql_$1.log 2>&1; echo "完成 CoSQL $1 $(date +%m-%d_%H:%M)" >> $E/run.log; }
(r p0) & (r p3; r p5) & wait
POOL="0=e316c_p0,1=e316c_plan2,2=e316c_edit,3=e316c_p3,4=e316c_e005,5=e316c_p5,6=e316c_chainrw,7=e316c_compedit"
$PY src/experiments/e237_sync_consensus/sync_consensus.py dev --mode replace --tag e316cps --min_votes 5 --pool_replace "$POOL" > $E/cosql_pure_sync.log 2>&1
echo "完成 CoSQL 纯范式池同步 $(date +%m-%d_%H:%M)" >> $E/run.log

echo "P2d CoSQL SC@8 开始 $(date +%m-%d_%H:%M)" >> $E/run.log
$PY $E/sc_run.py e316c_e055fp_lesson e316csc > $E/cosql_sc_ind.log 2>&1 && $PY $E/sc_run.py e316c_e055fp_lesson e316csc --sync > $E/cosql_sc_sync.log 2>&1
echo "完成 CoSQL SC@8 生成 $(date +%m-%d_%H:%M)" >> $E/run.log

# 评估(CoSQL 部署栈:DS=cosql、CACHE、路由各键为空)
export DS=cosql CACHE=$C/cache_cosql.jsonl
CJC=$E/chan_eval_cosql_r2p.json
cdeploy() {
  local T=$1 R=$2
  local X=$(echo "$R" | tr ',' '\n' | awk '{printf "%s%d=%s", (NR>1?",":""), NR-1, $0}')
  ( exec 9>/data/fxy/.chan_eval.lock; flock 9
    for r in $(echo "$R" | tr ',' '\n'); do
      { [ -f $CJC ] && python3 -c "import json,sys; sys.exit(0 if '$r' in json.load(open('$CJC')) else 1)"; } || CHAN_OUT=$CJC $PY src/experiments/reserve_pool/chan_eval.py src/runs/$r > /dev/null 2>&1
    done
    mkdir -p $OUT
    ROUTE_SRC=det TAG=$T $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json $CJC --x "$X" > $E/stack_$T.log 2>&1
    cp $OUT/pred_${T}_X.sql $E/pred_${T}_S.sql )
  ROUTE_PATH=$E/empty_route.jsonl RUNS=$R CACHE_TAG=$T XPRED=$E/pred_${T}_S.sql OUTPRED=$E/pred_${T}_X.sql $PY $E/deploy_any.py 2>&1 | grep -v -i "warn\|AST v" > $E/deploy_$T.log
  env INPRED=$E/pred_${T}_X.sql $EQ W13=1 $PY $E/em_rewrite_abl.py dev $E/pred_${T}_em.sql > /dev/null 2>&1
}
PN=e316c_p0,e316c_plan2,e316c_edit,e316c_p3,e316c_e005,e316c_p5,e316c_chainrw,e316c_compedit
PS=$(echo $PN | tr ',' '\n' | sed 's/^/e316cps_/' | paste -sd,)
SI=$(for k in 0 1 2 3 4 5 6 7; do printf "e316csc_s$k,"; done); SI=${SI%,}
SY=$(for k in 0 1 2 3 4 5 6 7; do printf "e316cscy_s$k,"; done); SY=${SY%,}
for spec in "e316cpn:$PN" "e316cps:$PS" "e316csci:$SI" "e316cscy:$SY"; do
  R=${spec#*:}; ok=1; for r in $(echo $R | tr ',' '\n'); do [ "$(wc -l < src/runs/$r/traces.jsonl 2>/dev/null || echo 0)" -ge 1007 ] || ok=0; done
  [ $ok = 1 ] && cdeploy ${spec%%:*} "$R" || echo "跳过 ${spec%%:*}(轨迹不完整)" >> $E/cosql_more_eval.log
done
FZ=$E/pred_e316cfz_em.sql; NS=$E/pred_e316cns_em.sql
{ echo "=== P2c 纯范式池(同步)对 冻结(同步)(A = 冻结)"; cmp6 $FZ $E/pred_e316cps_em.sql cpure_sync; imb $FZ $E/pred_e316cps_em.sql "CoSQL 纯范式 vs 冻结(同步)"
  echo "=== P2c 纯范式池(不同步)对 冻结(不同步)(A = 冻结)"; cmp6 $NS $E/pred_e316cpn_em.sql cpure_ns
  echo "=== P2c 纯范式池:同步 对 不同步"; cmp6 $E/pred_e316cpn_em.sql $E/pred_e316cps_em.sql cpure_c2; imb $E/pred_e316cpn_em.sql $E/pred_e316cps_em.sql "CoSQL 纯范式 同步 vs 不同步"
  echo "=== P2d C1:冻结不同步池 对 SC@8 独立(A = SC@8)"; cmp6 $E/pred_e316csci_em.sql $NS csc_c1; imb $E/pred_e316csci_em.sql $NS "CoSQL 池(不同步) vs SC@8"
  echo "=== P2d SC@8 同步 对 独立"; cmp6 $E/pred_e316csci_em.sql $E/pred_e316cscy_em.sql csc_c2
  echo "Rose-SQL 8B CoSQL:QM-EM 63.16 / QM-EX 74.48 / QM-TS 68.62 / IM-EM 36.18 / IM-EX 50.85 / IM-TS 41.30"
} > $E/result_cosql_more.log 2>&1
echo "P2d 完成 $(date +%m-%d_%H:%M)" >> $E/run.log
