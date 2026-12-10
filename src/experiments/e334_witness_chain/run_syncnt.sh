#!/bin/bash
# e334 步骤 17:槽 7 = plan2 无 think(四划分静态对空槽 IM 全正)—— 门控同步(C2 τ=5 + A7 门控)重跑，两数据集同配置、当前代码、无路由，随后正式栈。
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:. R2_PREC=1
D=src/experiments/e334_witness_chain; L=$D/run_syncnt.log; SY=src/experiments/e237_sync_consensus/sync_consensus.py
SP="0=e316r_e215d_e055fp_lessonfirst,1=e316r_e139_plan2,2=e316r_e139_edit,3=e316r_e224d_e170_fix,4=e316r_e139_e005,5=e316r_e179d_opfirst_a7,6=e316r_e142_chainrw_bankv2,7=e302d_plan2_nt"
CO="0=e316c_e055fp_lesson,1=e316c_plan2,2=e316c_edit,3=e316c_e170fix,4=e316c_e005,5=e316c_a7,6=e316c_chainrw,7=e334c_plan2nt"
echo "开始 $(date +%m-%d_%H:%M)" >> $L
( $PY $SY dev --mode replace --tag e334snts --min_votes 5 --force_chains 5 --pool_replace "$SP" > $D/sync_e334snts.log 2>&1; echo "同步完成 SParC $(date +%m-%d_%H:%M)" >> $L ) &
( $PY $SY dev --mode replace --tag e334cnts --min_votes 5 --force_chains 5 --pool_replace "$CO" > $D/sync_e334cnts.log 2>&1; echo "同步完成 CoSQL $(date +%m-%d_%H:%M)" >> $L ) &
wait
RS=$(echo "$SP" | tr ',' '\n' | sed 's/^[0-9]=//' | sed 's/^/e334snts_/' | paste -sd,)
RC=$(echo "$CO" | tr ',' '\n' | sed 's/^[0-9]=//' | sed 's/^/e334cnts_/' | paste -sd,)
bash $D/formal.sh e334snts sparc $RS none "" $D/pred_e334s7_em.sql
bash $D/formal.sh e334cnts cosql $RC none "" $D/pred_e334c7_em.sql
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
