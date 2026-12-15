set -eu
. src/experiments/e547_public_state/env.sh
for n in 1 2 3;do
 python -u $p/abstain.py $n
 python -u $p/stack.py $n gate >$p/gate_score$n.log 2>&1
 if python $p/verify_gate.py $n;then exit 0;fi
done
exit 1
