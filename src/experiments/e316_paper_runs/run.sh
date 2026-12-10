#!/bin/bash
# e316 驱动(setsid nohup 启动):引擎核对 → 按 train 定 SC 基座 → [GPU] SC@8 独立 → SC@8 同步 → SC 评估;[CPU 并行] P0 dev 部署变体 → P0 核心分析
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e316_paper_runs; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
echo "驱动开始 $(date +%m-%d_%H:%M)" >> $E/run.log
NO_PROXY=localhost,127.0.0.1 $PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine.log 2>&1 || { echo "引擎不一致,停止 $(date +%m-%d_%H:%M)" >> $E/run.log; exit 1; }
echo "引擎一致 $(date +%m-%d_%H:%M)" >> $E/run.log
$PY $E/pick_base.py > $E/pick_base.log 2>&1 || { echo "pick_base 失败 $(date +%m-%d_%H:%M)" >> $E/run.log; exit 1; }
BASE=$(cat $E/sc_base.txt); echo "SC 基座 = $BASE $(date +%m-%d_%H:%M)" >> $E/run.log
# 冒烟:前 2 段跑两遍(同种子),核对可复现与首轮多样
$PY $E/sc_run.py $BASE e316smk --max 2 > $E/sc_smoke.log 2>&1 && $PY $E/sc_run.py $BASE e316smk2 --max 2 >> $E/sc_smoke.log 2>&1 \
  || { echo "SC 冒烟失败,停止 $(date +%m-%d_%H:%M)" >> $E/run.log; exit 1; }
$PY - >> $E/sc_smoke.log 2>&1 <<'EOF'
import json
L = lambda tag, k: {(str(t['dialog_id']), int(t['turn_id'])): t['response'] for t in map(json.loads, open(f'src/runs/{tag}_s{k}/traces.jsonl', encoding='utf-8'))}
A = [L('e316smk', k) for k in range(8)]; B = [L('e316smk2', k) for k in range(8)]
same = sum(A[k][x] == B[k].get(x) for k in range(8) for x in A[k]); tot = sum(len(a) for a in A)
print(f'同种子两次逐字相同 {same}/{tot};首轮 8 条链不同回复 {len({A[k][("0", 0)] for k in range(8)})} 种')
EOF
tail -1 $E/sc_smoke.log >> $E/run.log
( $PY $E/sc_run.py $BASE e316sc > $E/sc_ind.log 2>&1 && echo "完成 SC@8 独立 $(date +%m-%d_%H:%M)" >> $E/run.log \
  && $PY $E/sc_run.py $BASE e316sc --sync > $E/sc_sync.log 2>&1 && echo "完成 SC@8 同步 $(date +%m-%d_%H:%M)" >> $E/run.log \
  && bash $E/sc_eval.sh > $E/sc_eval.log 2>&1; echo "SC 段结束 $(date +%m-%d_%H:%M)" >> $E/run.log ) &
bash $E/p0_dev.sh > $E/p0_dev.log 2>&1
$PY $E/p0_core.py > $E/p0_core.log 2>&1; echo "完成 P0 核心分析 $(date +%m-%d_%H:%M)" >> $E/run.log
wait
echo "驱动完成 $(date +%m-%d_%H:%M)" >> $E/run.log
