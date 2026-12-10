#!/bin/bash
# e318 驱动(setsid nohup;等 e316 P4 完成且 8B 恢复、引擎一致后开跑)。新配置 = 冻结配置改三处:
#   槽 0 去首轮经验(e312d_p0 / e312t_p0 / e316c_p0,已有);槽 1 plan2 改两步一次调用(plan_single_call,新跑);槽 5 去 A7 门控(e313d_p5 已有 / train、CoSQL 新跑)。
# 其余槽同重建基线;同步 τ=5;SParC dev / CoSQL 正式栈、train 镜像复刻栈;重点看 CoSQL 的 QM-TS 与 IM。
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
X=src/experiments/e318_plan1_nogate; L=$X/run.log
until grep -qE "8B 已恢复,引擎一致|8B 恢复后引擎仍不一致" $E/run.log; do sleep 300; done
grep -q "8B 恢复后引擎仍不一致" $E/run.log && { echo "8B 引擎不一致,停止 $(date +%m-%d_%H:%M)" >> $L; exit 1; }
echo "e318 开始 $(date +%m-%d_%H:%M)" >> $L
# 冒烟:新 plan2(一次调用)前 2 段 —— 每轮须解析出 SQL
rm -rf src/runs/e318smk_plan1; $PY -m mtsql --config $X/cfg/e318smk_plan1.yaml > $X/smoke.log 2>&1
$PY - >> $L 2>&1 <<'EOF'
import json, sys
T = [json.loads(l) for l in open('src/runs/e318smk_plan1/traces.jsonl', encoding='utf-8')]
bad = [t for t in T if not (t['pred_sql'] or '').upper().startswith(('SELECT', 'WITH'))]
print(f'冒烟:{len(T)} 轮,解析不出 SQL {len(bad)} 轮;样例回复尾部:{T[0]["response"][-240:]!r}')
sys.exit(1 if bad or not T else 0)
EOF
[ $? = 0 ] || { echo "冒烟失败,停止 $(date +%m-%d_%H:%M)" >> $L; exit 1; }
r() { n=$(wc -l < src/runs/$1/traces.jsonl 2>/dev/null || echo 0); [ "$n" -ge $2 ] || $PY -m mtsql --config $X/cfg/$1.yaml > $X/run_$1.log 2>&1; echo "完成 $1 $(date +%m-%d_%H:%M)" >> $L; }
(r e318d_plan1 1203; r e318t_plan1 1233) & g1=$!
(r e318c_plan1 1007; r e318t_a7ng 1233; r e318c_a7ng 1007) & g2=$!
wait $g1 $g2
S=src/experiments/e237_sync_consensus/sync_consensus.py
DP="0=e312d_p0,1=e318d_plan1,2=e316r_e139_edit,3=e316r_e224d_e170_fix,4=e316r_e139_e005,5=e313d_p5,6=e316r_e142_chainrw_bankv2,7=e312d_p7"
TP="0=e312t_p0,1=e318t_plan1,5=e318t_a7ng"
CP="0=e316c_p0,1=e318c_plan1,2=e316c_edit,3=e316c_e170fix,4=e316c_e005,5=e318c_a7ng,6=e316c_chainrw,7=e316c_compedit"
( $PY $S dev --mode replace --tag e318ds --min_votes 5 --pool_replace "$DP" > $X/sync_dev.log 2>&1; echo "完成 dev 同步 $(date +%m-%d_%H:%M)" >> $L ) & s1=$!
( $PY $S train --mode replace --tag e318ts --min_votes 5 --pool_replace "$TP" > $X/sync_train.log 2>&1; echo "完成 train 同步 $(date +%m-%d_%H:%M)" >> $L ) & s2=$!
( $PY $S dev --mode replace --tag e318cs --min_votes 5 --pool_replace "$CP" > $X/sync_cosql.log 2>&1; echo "完成 CoSQL 同步 $(date +%m-%d_%H:%M)" >> $L ) & s3=$!
wait $s1 $s2 $s3
bash $X/eval.sh > $X/eval.log 2>&1
echo "e318 完成 $(date +%m-%d_%H:%M)" >> $L
