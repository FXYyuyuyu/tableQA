set -eu
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
p=src/experiments/e546_public_p7
py=/data/fxy/envs/CoE-SQL/bin/python
"$py" -u "$p/minimal.py" sparc >$p/min_sparc.log 2>&1 &
sid=$!
"$py" -u "$p/minimal.py" cosql >$p/min_cosql.log 2>&1
wait $sid
"$py" -u "$p/minscore.py" >$p/minscore.log 2>&1
