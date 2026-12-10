#!/bin/bash
# e340:等 e339 dev 生成完,通道 8017 跑 pf_lit pf_inh,通道 8018 跑 pf_val pf_alt,同时在 8018 上做 gold 互证(关 think,负载小)
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e340_error_targeted; D=src/experiments/e339_diverse_prompts; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
until grep -q "完成 dev decomp_th" $D/run_dev.log && grep -q "完成 dev schemag_th" $D/run_dev.log; do sleep 30; done
tmux new-session -d -s e340l17 "bash $E/run_lane.sh 8017 pf_lit pf_inh"
tmux new-session -d -s e340l18 "bash $E/run_lane.sh 8018 pf_val pf_alt"
export PYTHONPATH=src:. NO_PROXY=localhost,127.0.0.1 R2_PREC=1
for ds in sparc cosql; do $PY $E/corroborate.py $ds 8018 >> $E/corrob_gen.log 2>&1; done
echo 互证生成结束 >> $E/corrob_gen.log
