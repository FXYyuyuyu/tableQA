#!/bin/bash
# e316 P0:评测协议三栏(不在评测前叠加 H1b;compare_h1.py 默认对两边都叠加 H1b,会把"无 H1b"栏抹平)。A = 冻结完整提交(文件内已含 H1b)。
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e316_paper_runs; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
while pgrep -f "e316_paper_runs/p0_dev.sh" > /dev/null; do sleep 30; done
B=src/experiments/e313_frozen/pred_e313b_em.sql
{ echo "协议栏(NO_H1B 评测):core = 选择核心(无 e286、无改写、无 H1b);raw = + e286 稳健代表;eq = + 原库结果不变改写(W1/W2、W4–W12、W15);"
  echo "full = + 惯例规则(H1b、W13)= 冻结提交;noh1b / now13 / no286 = 完整去掉一项"
  for f in core raw eq full noh1b now13 no286; do echo "=== 协议 $f(A = 冻结完整)"
    NO_H1B=1 $PY $E/compare6.py $B $E/pred_pr_$f.sql pr6_$f 2>&1 | grep -v "Warning\|it/s" | sed -n '2,6p'; done
} > $E/result_protocol.log 2>&1
echo "完成 P0 评测协议三栏 $(date +%m-%d_%H:%M)" >> $E/run.log
