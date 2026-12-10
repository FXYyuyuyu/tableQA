#!/bin/bash
# e316 P1 评估:SC@8(独立 / 同步)走与冻结配置相同的 dev 正式部署栈;路由关闭(路由候选来自我方系统,会污染 SC 基线),
# 我方对照用 p0_dev.sh 的无路由版本(e316nsnr 不同步、e316nr 同步)。
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
SI=$(for k in 0 1 2 3 4 5 6 7; do printf "e316sc_s$k,"; done); SI=${SI%,}
SY=$(for k in 0 1 2 3 4 5 6 7; do printf "e316scy_s$k,"; done); SY=${SY%,}
for r in $(echo "$SI,$SY" | tr ',' '\n'); do n=$(wc -l < src/runs/$r/traces.jsonl 2>/dev/null || echo 0); [ "$n" -ge 1203 ] || { echo "轨迹不完整:$r $n/1203,停止"; exit 1; }; done
deploy e316sci "$SI" none
deploy e316scy "$SY" none
{ echo "=== C1:我方不同步池(无路由)对 SC@8 独立(A = SC@8)"; cmp6 $E/pred_e316sci_em.sql $E/pred_e316nsnr_em.sql sc_to_pool; imb $E/pred_e316sci_em.sql $E/pred_e316nsnr_em.sql "池(不同步) vs SC@8(独立)"
  echo "=== C2 泛化:SC@8 同步 对 SC@8 独立(A = 独立)"; cmp6 $E/pred_e316sci_em.sql $E/pred_e316scy_em.sql sci_to_scy; imb $E/pred_e316sci_em.sql $E/pred_e316scy_em.sql "SC@8 同步 vs 独立"
  echo "=== 完整对照:我方同步池(无路由)对 SC@8 同步(A = SC@8 同步)"; cmp6 $E/pred_e316scy_em.sql $E/pred_e316nr_em.sql scy_to_nr; imb $E/pred_e316scy_em.sql $E/pred_e316nr_em.sql "我方(同步) vs SC@8(同步)"
  echo "=== 单链(chan_eval TS)"; python3 -c "
import json; C=json.load(open('$CJ'))
for n in '$SI,$SY'.split(','):
    ts=C[n]['ts']; print(f'  {n:<16} {100*sum(map(int,ts.values()))/len(ts):.2f}')"
} > $E/result_sc.log 2>&1
$PY $E/sc_curve.py > $E/sc_curve.log 2>&1        # SC@k 与程式池 k 条子集曲线(复刻栈,无路由)
