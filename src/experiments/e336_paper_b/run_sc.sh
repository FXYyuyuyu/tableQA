#!/bin/bash
# e336(11-03,论文 B 路线补数):同算力对照 SC@8(槽 0 配置温度采样 8 条独立轨迹,e316sc_/e316csc_)过当前正式栈(与部署 7 链 e335ng_* 同栈同开关),
# 对照 = 部署 7 链(A7 无门控、不同步)。顺序执行,不并发。
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e334_witness_chain; L=src/experiments/e336_paper_b/run_sc.log
echo "开始 $(date +%m-%d_%H:%M)" >> $L
SS=$(for i in 0 1 2 3 4 5 6 7; do printf "e316sc_s$i,"; done); SS=${SS%,}
CS=$(for i in 0 1 2 3 4 5 6 7; do printf "e316csc_s$i,"; done); CS=${CS%,}
bash $D/formal.sh e336sc_s sparc $SS none "" $D/pred_e335ng_s_em.sql
bash $D/formal.sh e336sc_c cosql $CS none "" $D/pred_e335ng_c_em.sql
cp $D/result_e336sc_s.log $D/result_e336sc_c.log src/experiments/e336_paper_b/
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
