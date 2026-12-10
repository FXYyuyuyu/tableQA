#!/bin/bash
# e335(用户 11-03 锚点):edit 链给出此前各轮 SQL、模型自定锚点(edit_anchor)。train 设计:CoSQL train(对照 = e326t_edit)、SParC train(对照 = 同时重跑的 e335s_edit_ctl)。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8 NO_PROXY=localhost,127.0.0.1
E=src/experiments/e335_flow_paradigms; L=$E/run_edit_anc.log
echo "开始 $(date +%m-%d_%H:%M)" >> $L
( $PY -m mtsql --config $E/cfg/c_edit_anc.yaml > $E/gen_c_edit_anc.log 2>&1 ) &
( $PY -m mtsql --config $E/cfg/s_edit_ctl.yaml > $E/gen_s_edit_ctl.log 2>&1 ) &
( $PY -m mtsql --config $E/cfg/s_edit_anc.yaml > $E/gen_s_edit_anc.log 2>&1 ) &
wait
echo "生成完成 $(date +%m-%d_%H:%M)" >> $L
