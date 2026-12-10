#!/bin/bash
# e335 用户 11-04:条件化示例(首轮关、追问开)+ 追问示例按"本链上一轮 SQL 骨架"重排(LS)——subgoal_cs / linkfirst_cs,train 镜像(设计在 train)。
# 生成后:multi_dm.py(SUF=_cs,同 12 项预登记清单，另报首轮 / 追问翻对翻错)+ recall_mon(首轮 / 追问召回监控)。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1 NP=8 NO_PROXY=localhost,127.0.0.1
E=src/experiments/e335_flow_paradigms; L=$E/run_cs.log; F='warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^$'
until grep -q "引擎一致\|四次均不一致" $E/serve2.log 2>/dev/null; do sleep 30; done
grep -q "四次均不一致" $E/serve2.log && { echo "引擎不一致，未启动" >> $L; exit 1; }
echo "开始 $(date +%m-%d_%H:%M)" >> $L
for m in subgoal linkfirst; do
  ( $PY -m mtsql --config $E/cfg/s_${m}_cs_a.yaml > $E/gen_s_${m}_cs_a.log 2>&1 ) &
  ( $PY -m mtsql --config $E/cfg/s_${m}_cs_b.yaml > $E/gen_s_${m}_cs_b.log 2>&1 ) &
  ( $PY -m mtsql --config $E/cfg/c_${m}_cs.yaml > $E/gen_c_${m}_cs.log 2>&1 ) &
  wait
  $PY src/experiments/e334_witness_chain/merge.py e247t5_e147_plan2 e335s_${m}_cs e335s_${m}_cs_a e335s_${m}_cs_b >> $L 2>&1
  echo "生成完成 ${m}_cs $(date +%m-%d_%H:%M)" >> $L
done
for s in sparc cosql; do SUF=_cs $PY $E/multi_dm.py $s train 2>&1 | grep -v -i "$F" >> $E/multi_cs.log; done
$PY $E/recall_mon.py sparc train sgcs=e335s_subgoal_cs@8 lfcs=e335s_linkfirst_cs@8 2>&1 | grep -v -i "$F" >> $E/recall_mon_cs.log
$PY $E/recall_mon.py cosql train sgcs=e335t_subgoal_cs@8 lfcs=e335t_linkfirst_cs@8 2>&1 | grep -v -i "$F" >> $E/recall_mon_cs.log
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
