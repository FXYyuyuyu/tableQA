#!/bin/bash
# e160 dev:e057 槽 + 答案形状 → 通道评测 → 完整栈替换槽 3 → 两边叠加 H1b 比较
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e160_shape_values
echo "=== $(date +%H:%M:%S) [1/4] dev 生成 e160d_shape"
PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config $D/e160d_shape.yaml 2>&1 | grep -E "metrics|Error|Traceback" | head -3
echo "=== $(date +%H:%M:%S) [2/4] 通道评测(R1/R2 + 官方测试库)"
PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python src/experiments/reserve_pool/chan_eval.py src/runs/e160d_shape 2>&1 | grep -v Warning | tail -6
echo "=== $(date +%H:%M:%S) [3/4] 完整部署栈:X=新(槽3←e160d_shape),Y=现役"
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e138a_full_hist,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
X="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e160d_shape,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
ROUTE_SRC=det TAG=e160 PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$X" --y "$Y" 2>&1 | grep -v "Warning\|it/s\]" | sed -n '/=== 官方六指标/,/=== 首轮/p'
echo "=== $(date +%H:%M:%S) [4/4] 两边叠加 H1b 后比较"
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python $D/compare_h1.py $OUT/pred_e160_Y.sql $OUT/pred_e160_X.sql e160 2>&1 | grep -v "Warning\|it/s\]"
echo "=== 全部完成 $(date +%H:%M:%S)"
