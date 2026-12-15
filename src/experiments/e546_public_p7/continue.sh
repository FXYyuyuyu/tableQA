set -eu
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
p=src/experiments/e546_public_p7
py=/data/fxy/envs/CoE-SQL/bin/python
while tmux has-session -t '=e546_score' 2>/dev/null; do sleep 10; done
test -s "$p/eval/report_dev_cosql.json"
for n in 2 3; do
    "$py" -u "$p/repeat.py" sparc "$n" >$p/repeat_sparc$n.log 2>&1 &
    sid=$!
    "$py" -u "$p/repeat.py" cosql "$n" >$p/repeat_cosql$n.log 2>&1
    wait $sid
    "$py" -u "$p/rescore.py" "$n" >$p/score$n.log 2>&1
done
"$py" "$p/route.py"
"$py" "$p/report.py" >$p/report.log
