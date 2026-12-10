#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e217_first_lesson_all
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
until grep -q "DECISION" src/experiments/e216_first_bank/train_compare.log 2>/dev/null; do sleep 60; done
if grep -q "DECISION B" src/experiments/e216_first_bank/train_compare.log; then BANK=src/experiments/e216_first_bank/bank_first.jsonl; E055=e216_e055fp_firstB; else BANK=src/experiments/e212_full_bank/bank_full.jsonl; E055=e216_e055fp_firstA; fi
echo "经验库 $BANK;e055 基准 $E055"
mk() { cp $1 $D/$2.yaml; sed -i -e "s/^run_name: .*/run_name: e217_$2_first/" -e "s#^base_url: .*#base_url: http://localhost:$3/v1#" $D/$2.yaml; printf "lesson_bank: $BANK\nlesson_k: 3\nlesson_scope: first\n" >> $D/$2.yaml; }
mk src/runs/e170_shapefirst_vhfollow/config.yaml e170 8017
mk src/runs/e147_plan2/config.yaml plan2 8018
mk src/runs/e147_chainrw_v2/config.yaml chainrw 8017
mk src/runs/e147_compedit/config.yaml compedit 8018
mk src/experiments/e179_ref_objects/e179_train_A7.yaml a7 8017
r() { PYTHONPATH=src:. $PY -m mtsql --config $D/$1.yaml > $D/run_$1.log 2>&1; }
(r e170; r chainrw; r a7) &
(r plan2; r compedit) &
wait
PYTHONPATH=src:. $PY $D/lesson_eval.py $E055 2>&1 | grep -v -i "warn\|unsupported" | tee $D/eval_train.log
echo "=== 全部完成"
