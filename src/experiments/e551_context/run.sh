set -eu
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 NO_PROXY=127.0.0.1,localhost
export PATH=/data/fxy/envs/CoE-SQL/bin:$PATH
p=src/experiments/e551_context
for n in 1 2 3 4 5; do
    python -u "$p/generate.py" sparc "$n" >"$p/sparc$n.log" 2>&1 &
    pid=$!
    python -u "$p/generate.py" cosql "$n" >"$p/cosql$n.log" 2>&1
    wait "$pid"
    python -u "$p/stack.py" "$n" >"$p/score$n.log" 2>&1
    if python "$p/verify.py" "$n"; then exit 0; fi
done
exit 1
