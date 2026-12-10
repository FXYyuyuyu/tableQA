#!/bin/sh
cd /data/fxy/workspace/text2sql-multiturn-GPT || exit 1
export PYTHONPATH=src NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -u src/experiments/e350_normalized_history/generate.py "$1"
