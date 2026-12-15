set -eu
. src/experiments/e547_public_state/env.sh
for n in 1 2 3;do
 python -u $p/simple.py sparc $n >$p/short_sparc$n.log 2>&1 &
 sid=$!
 python -u $p/simple.py cosql $n >$p/short_cosql$n.log 2>&1
 wait $sid
 python -u $p/stack.py $n short >$p/short_score$n.log 2>&1
 if python $p/check_simple.py $n;then exit 0;fi
done
exit 1
