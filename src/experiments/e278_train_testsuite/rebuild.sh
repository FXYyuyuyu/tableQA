#!/bin/bash
# e278:字面值排序修正后重建 dev / train 副本,重做 dev 验证与 train 打标
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e278_train_testsuite; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
rm -rf $E/suite_dev $E/suite_train
$PY $E/gen.py dev 40 /data/fxy/workspace/text2sql-multiturn-GPT/$E/suite_dev > $E/rebuild.log 2>&1
DBS=$($PY -c "
import json,sys; sys.path[:0]=['src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
D=load_dialogues('sparc','train'); I=json.load(open('src/experiments/e147_train_mirror/mirror_ids.json'))
print(','.join(sorted({D[i]['database_id'] for i in I})))" 2>/dev/null)
$PY $E/gen.py train 40 /data/fxy/workspace/text2sql-multiturn-GPT/$E/suite_train "$DBS" >> $E/rebuild.log 2>&1
$PY $E/validate.py $E/suite_dev 2>&1 | grep -v -i warn > $E/validate_v2.log
$PY $E/label.py 2>&1 | grep -v -i "warn\|AST v\|QM-TS  70\|内聚度\|关系  \|执行签名  \|端到端" > $E/label_train.log
echo "=== 全部完成 $(date +%H:%M)" >> $E/rebuild.log
