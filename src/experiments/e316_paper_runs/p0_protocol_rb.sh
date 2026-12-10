#!/bin/bash
# e316:重建基线(同步、含路由,pred_e316rbs_*)上的评测协议三栏;评测前不叠加 H1b(compare6.py NO_H1B=1);A = 重建完整提交
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e316_paper_runs; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
EQ="W4=1 W5=1 W5B=1 W6=1 W7=1 W9=1 W11=1 W12=1 W15=1"; A=$E/em_rewrite_abl.py; X1=$E/pred_e316rbs_X.sql; X0=$E/pred_e316rbs_S.sql; B=$E/pred_e316rbs_em.sql
env INPRED=$X0 NO_H1B=1 NO_BASE=1 $PY $A dev $E/pred_rb_core.sql > /dev/null 2>&1
env INPRED=$X1 NO_H1B=1 NO_BASE=1 $PY $A dev $E/pred_rb_raw.sql > /dev/null 2>&1
env INPRED=$X1 NO_H1B=1 $EQ $PY $A dev $E/pred_rb_eq.sql > /dev/null 2>&1
env INPRED=$X1 NO_H1B=1 $EQ W13=1 $PY $A dev $E/pred_rb_noh1b.sql > /dev/null 2>&1
env INPRED=$X1 $EQ $PY $A dev $E/pred_rb_now13.sql > /dev/null 2>&1
{ for f in core raw eq noh1b now13; do echo "=== 重建 协议 $f(A = 重建完整)"; NO_H1B=1 $PY $E/compare6.py $B $E/pred_rb_$f.sql rb6_$f 2>&1 | grep -v "Warning\|it/s" | sed -n '2,6p'; done; } > $E/result_protocol_rb.log 2>&1
echo "完成 重建基线评测协议 $(date +%m-%d_%H:%M)" >> $E/run.log
