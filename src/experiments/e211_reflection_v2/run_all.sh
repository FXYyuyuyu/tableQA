#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e211_reflection_v2
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
until grep -q "完成\|Traceback" $D/build_bank_v2.log; do sleep 30; done
for v in nosteps steps; do
  (PYTHONPATH=src:. $PY -m mtsql --config $D/e055fp_$v.yaml > $D/run_$v.log 2>&1; echo '=== 全部完成' >> $D/run_$v.log) &
done
wait
sed -e "s/LR = {k: v for k, v in {'O·e170槽': 'e208_e170_lesson', 'e055首轮池': 'e209_e055fp_lesson', 'e005': 'e209_e005_lesson', '编辑词表': 'e209_compedit_lesson'}/LR = {k: v for k, v in {'e055首轮池': RUNX}/" src/experiments/e209_selective_lesson/multi_gate2.py > $D/gate_eval.py
sed -i "s/^LR = /RUNX = os.environ['RUNX']\nLR = /" $D/gate_eval.py
for r in e209_e055fp_lesson e211_e055fp_v2nosteps e211_e055fp_v2steps; do echo "### e055fp 槽 = $r"; RUNX=$r PYTHONPATH=src:. $PY $D/gate_eval.py 2>&1 | grep -v -i "warn\|unsupported" | grep "单链\|胜出票 ≤8\|胜出票 ≤6"; done
echo "=== 评估完成"
