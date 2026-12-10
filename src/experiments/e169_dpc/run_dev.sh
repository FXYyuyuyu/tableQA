#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
P=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
$P src/experiments/e169_dpc/dpc.py build dev && $P src/experiments/e169_dpc/dpc.py solve dev && $P src/experiments/e169_dpc/dpc.py eval dev
echo "=== 全部完成"
