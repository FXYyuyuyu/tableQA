set -eu
. src/experiments/e550_context/env.sh
mode=${1:-context}
out=$p
if [ "$mode" = dual ]; then
    out=$p/dual
    mkdir -p "$out"
fi
for n in 1 2 3 4 5; do
    if [ "$n" != 1 ] || [ "${RESUME_SCORE:-0}" != 1 ]; then
    python -u "$p/run550.py" sparc "$n" "$mode" >"$out/sparc$n.log" 2>&1 &
    sid=$!
    python -u "$p/run550.py" cosql "$n" "$mode" >"$out/cosql$n.log" 2>&1
    wait "$sid"
    fi
    python -u "$p/stack.py" "$n" "$mode" >"$out/score$n.log" 2>&1
    if python "$p/verify.py" "$n" "$mode"; then
        python "$p/results.py" "$mode" >"$out/report.log"
        exit 0
    fi
done
exit 1
