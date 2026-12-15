export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
p=src/experiments/e546_public_p7
/data/fxy/envs/CoE-SQL/bin/python -u $p/run.py "$1" >$p/$1.log 2>&1
