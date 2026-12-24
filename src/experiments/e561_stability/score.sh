set -eu
. src/experiments/e552_scale/env.sh
w=src/experiments/e561_stability
python "$w/prepare.py" "$@"
python -u "$w/score.py" "$@"
python "$w/summary.py"
