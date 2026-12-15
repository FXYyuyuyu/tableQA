set -eu
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
p=src/experiments/e546_public_p7
for ds in sparc cosql; do
  while ! grep -q "^DONE $ds" $p/$ds.log; do
    tmux has-session -t "=e546_$ds" || exit 1
    sleep 10
  done
done
/data/fxy/envs/CoE-SQL/bin/python -u $p/score.py >$p/score.log 2>&1
