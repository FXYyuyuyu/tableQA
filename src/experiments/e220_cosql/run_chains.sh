#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e220_cosql
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
VP=/home/fxy/software/miniconda3/envs/vllm/bin/python
until grep -q "全部完成" src/experiments/e219_own_retr_stack/run.log; do sleep 60; done
until ! pgrep -f "build_embeddings --dataset cosql" > /dev/null; do sleep 30; done
CUDA_VISIBLE_DEVICES="" HF_ENDPOINT=https://hf-mirror.com PYTHONPATH=src:. $VP $D/build_first_emb_cosql.py > $D/build_first_emb.log 2>&1
ls src/runs/ | grep cosql
r() { PYTHONPATH=src:. $PY -m mtsql --config $D/cfg/$1.yaml > $D/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)"; }
(r e055fp; r edit; r e005; r chainrw; r e055fp_lesson) &
(r plan2; r e170; r e007; r compedit) &
wait
PYTHONPATH=src:. $PY $D/build_pool_map_cosql.py
r a7
echo "=== 全部完成 $(date +%H:%M)"
