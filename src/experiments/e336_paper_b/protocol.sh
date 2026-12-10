#!/bin/bash
# e336:当前部署 7 链(e335ng_s / e335ng_c)的评测协议三栏(同 e316 p0_protocol_rb.sh;评测前不叠加 H1b,compare6.py NO_H1B=1;A = 部署完整提交)。
# 栏:core = 投票 + 修复 + 空结果回退 + 列名多数(multiswap_det 输出,不含簇内写法多数与改写);raw = + 簇内代表(e286 稳健子簇 + U/IX/NOJ2);
#     eq = + 原库结果不变的写法改写(W4–W12、W15);noh1b = + W13;now13 = eq + H1b;完整 = eq + W13 + H1b。
cd /data/fxy/workspace/text2sql-multiturn-GPT
until grep -q "全部完成" src/experiments/e336_paper_b/run_sc.log 2>/dev/null; do sleep 60; done
E=src/experiments/e316_paper_runs; D=src/experiments/e334_witness_chain; O=src/experiments/e336_paper_b; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
EQ="W4=1 W5=1 W5B=1 W6=1 W7=1 W9=1 W11=1 W12=1 W15=1"; A=$E/em_rewrite_abl.py
for T in e335ng_s e335ng_c; do
  if [ $T = e335ng_c ]; then export DS=cosql CACHE=src/experiments/e220_cosql/cache_cosql.jsonl; else unset DS CACHE; fi
  X0=$D/pred_${T}_S.sql; X1=$D/pred_${T}_X.sql; B=$D/pred_${T}_em.sql
  env INPRED=$X0 NO_H1B=1 NO_BASE=1 $PY $A dev $O/pred_${T}_core.sql > /dev/null 2>&1
  env INPRED=$X1 NO_H1B=1 NO_BASE=1 $PY $A dev $O/pred_${T}_raw.sql > /dev/null 2>&1
  env INPRED=$X1 NO_H1B=1 $EQ $PY $A dev $O/pred_${T}_eq.sql > /dev/null 2>&1
  env INPRED=$X1 NO_H1B=1 $EQ W13=1 $PY $A dev $O/pred_${T}_noh1b.sql > /dev/null 2>&1
  env INPRED=$X1 $EQ $PY $A dev $O/pred_${T}_now13.sql > /dev/null 2>&1
  { for f in core raw eq noh1b now13; do echo "=== $T 协议 $f(A = 部署完整,不叠加 H1b)"; NO_H1B=1 $PY $E/compare6.py $B $O/pred_${T}_$f.sql p336_${T}_$f 2>&1 | grep -v "Warning\|it/s" | sed -n '2,6p'; done; } > $O/protocol_$T.log 2>&1
done
echo "协议三栏完成 $(date +%m-%d_%H:%M)" >> $O/run_sc.log
