#!/bin/bash
# e334:7 链部署(去槽 7 compedit;用户 11-01"无用的槽可以删除")—— 门控同步池(C2 τ=5 + A7 门控)重跑同步，A7 链(槽 5)全量重生成(门控按 6 条其余链计);
# 两数据集同配置、当前代码、无路由;随后正式栈(选择端 DROP=7,占位运行不参与)。对照：选择端去槽 7(e334rs_d7 / e334cg_d7)与现役 e329sr / e329cr。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1
D=src/experiments/e334_witness_chain; L=$D/run_sync7.log; SY=src/experiments/e237_sync_consensus/sync_consensus.py
SP="0=e316r_e215d_e055fp_lessonfirst,1=e316r_e139_plan2,2=e316r_e139_edit,3=e316r_e224d_e170_fix,4=e316r_e139_e005,5=e316r_e179d_opfirst_a7,6=e316r_e142_chainrw_bankv2,7=NONE"
CO="0=e316c_e055fp_lesson,1=e316c_plan2,2=e316c_edit,3=e316c_e170fix,4=e316c_e005,5=e316c_a7,6=e316c_chainrw,7=NONE"
echo "开始 $(date +%m-%d_%H:%M)" >> $L
( $PY $SY dev --mode replace --tag e334s7 --min_votes 5 --force_chains 5 --pool_replace "$SP" > $D/sync_e334s7.log 2>&1; echo "同步完成 SParC $(date +%m-%d_%H:%M)" >> $L ) &
( $PY $SY dev --mode replace --tag e334c7 --min_votes 5 --force_chains 5 --pool_replace "$CO" > $D/sync_e334c7.log 2>&1; echo "同步完成 CoSQL $(date +%m-%d_%H:%M)" >> $L ) &
wait
RS=$(echo "$SP" | tr ',' '\n' | sed 's/^[0-9]=//' | head -7 | sed 's/^/e334s7_/' | paste -sd,),e316rs_e312d_p7
RC=$(echo "$CO" | tr ',' '\n' | sed 's/^[0-9]=//' | head -7 | sed 's/^/e334c7_/' | paste -sd,),e316cs_e316c_compedit
bash $D/formal.sh e334s7 sparc $RS none 7 $D/pred_e334rs_d7_em.sql
bash $D/formal.sh e334c7 cosql $RC none 7 $D/pred_e334cg_d7_em.sql
source src/experiments/e316_paper_runs/lib.sh
{ echo "#### SParC 7 链 对现役 e329sr"; cmp6 src/experiments/e329_select_audit/pred_e329sr_em.sql $D/pred_e334s7_em.sql s7; imb src/experiments/e329_select_audit/pred_e329sr_em.sql $D/pred_e334s7_em.sql "SParC 7 链 vs e329sr"
  echo "#### CoSQL 7 链 对现役 e329cr"; ( export DS=cosql CACHE=src/experiments/e220_cosql/cache_cosql.jsonl; cmp6 src/experiments/e329_select_audit/pred_e329cr_em.sql $D/pred_e334c7_em.sql c7; imb src/experiments/e329_select_audit/pred_e329cr_em.sql $D/pred_e334c7_em.sql "CoSQL 7 链 vs e329cr" ); } > $D/result_sync7_vs_cur.log 2>&1
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
