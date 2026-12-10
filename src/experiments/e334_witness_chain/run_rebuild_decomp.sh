#!/bin/bash
# e334:SParC 链池重建 −1.70 拆分(正式栈，无路由)。旧 = e313b(旧代码同步池),新 = e316rs(当前代码重建同步池)。
# 已知只有 plan2(历史分号，代码演进)与 e170_fix(原运行在偏差引擎)系统性改变，其余 5 链 SQL 99.75–100% 相同。
cd /data/fxy/workspace/text2sql-multiturn-GPT; D=src/experiments/e334_witness_chain
O=(e313b_e215d_e055fp_lessonfirst e313b_e139_plan2 e313b_e139_edit e313b_e224d_e170_fix e313b_e139_e005 e313b_e179d_opfirst_a7 e313b_e142_chainrw_bankv2 e313b_e312d_p7)
N=(e316rs_e316r_e215d_e055fp_lessonfirst e316rs_e316r_e139_plan2 e316rs_e316r_e139_edit e316rs_e316r_e224d_e170_fix e316rs_e316r_e139_e005 e316rs_e316r_e179d_opfirst_a7 e316rs_e316r_e142_chainrw_bankv2 e316rs_e312d_p7)
mix() { local o=(); for k in 0 1 2 3 4 5 6 7; do if [[ " $* " == *" $k "* ]]; then o+=(${N[$k]}); else o+=(${O[$k]}); fi; done; (IFS=,; echo "${o[*]}"); }
B=$D/pred_e334sr0_em.sql
bash $D/formal.sh e334h_p2 sparc $(mix 1) none "" $B
bash $D/formal.sh e334h_e170 sparc $(mix 3) none "" $B
bash $D/formal.sh e334h_p2e170 sparc $(mix 1 3) none "" $B
bash $D/formal.sh e334h_rest sparc $(mix 0 2 4 5 6 7) none "" $B
echo 全部完成 >> $D/formal.log
