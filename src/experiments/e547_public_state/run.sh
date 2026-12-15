set -eu
. src/experiments/e547_public_state/env.sh
for n in 1 2 3; do
  python -u $p/generate547.py sparc $n >$p/sparc$n.log 2>&1 &
  sid=$!
  python -u $p/generate547.py cosql $n >$p/cosql$n.log 2>&1
  wait $sid
  python -u $p/stack.py $n >$p/score$n.log 2>&1
  if python $p/verify.py $n; then exit 0; fi
done
exit 1
