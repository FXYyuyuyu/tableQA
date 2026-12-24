set -eu
. src/experiments/e552_scale/env.sh
export ROUND=3
w=src/experiments/e561_stability
set -- on0 on1 on2 on3 off0 off1 off2 off3
python -u "$w/score.py" "$@" >"$w/third.log" 2>&1 &
pid=$!
until [ "$(ls "$w"/on3/*.json |wc -l)" -eq 150 ];do sleep 5;done
python "$w/prepare.py" "$@"
touch "$w/ready3"
wait "$pid"
python "$w/summary.py"
