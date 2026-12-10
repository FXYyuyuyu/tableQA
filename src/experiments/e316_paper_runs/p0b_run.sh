#!/bin/bash
# e316 P0b(setsid nohup 启动):SParC 冻结池 7 条旧链用当前代码完整重跑(独立运行,e316r_*),逐轮对比原运行;
# 前 3 段核对:SQL 全同,但 plan2 / edit 回复的 SQL 行少了末尾分号(e256 解析改动),e170_fix 推理文本不同(10-13 之后提示有改动)。
# 全部 SQL 逐轮相同 ⇒ 沿用 e313b 并接着跑 P3;否则停下待核(P3 不自动开跑)。等 P1(SC@8)与 P2b(CoSQL)的 GPU 段结束后开跑。
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e316_paper_runs; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
until grep -q "SC 段结束" $E/run.log && grep -qE "P2b CoSQL 完成|P2b.*停止" $E/run.log; do sleep 120; done
echo "P0b 开始 $(date +%m-%d_%H:%M)" >> $E/run.log
mkdir -p $E/cfg/rerun
r() { sed "s/^run_name: .*/run_name: e316r_$1/" src/runs/$1/config.yaml > $E/cfg/rerun/$1.yaml
      $PY -m mtsql --config $E/cfg/rerun/$1.yaml > $E/rerun_$1.log 2>&1; echo "完成 P0b $1 $(date +%m-%d_%H:%M)" >> $E/run.log; }
(r e215d_e055fp_lessonfirst; r e139_edit; r e139_e005; r e142_chainrw_bankv2) &
(r e139_plan2; r e224d_e170_fix; r e179d_opfirst_a7) &
wait
$PY - > $E/rerun_identity.log 2>&1 <<'EOF'
import json
L = lambda r: {(str(t['dialog_id']), int(t['turn_id'])): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'))}
allsame = True
for r in ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2']:
    a, b = L('e316r_' + r), L(r); ks = sorted(b)
    s = sum(a.get(k, {}).get('pred_sql') == b[k]['pred_sql'] for k in ks); resp = sum(a.get(k, {}).get('response') == b[k]['response'] for k in ks)
    allsame &= s == len(ks)
    print(f'{r:<28} 轮 {len(a)}/{len(ks)}  SQL 逐轮相同 {s}/{len(ks)} ({100 * s / len(ks):.2f}%)  回复逐字相同 {resp}/{len(ks)}')
print('结论:' + ('全部 SQL 逐轮相同 ⇒ 沿用 e313b' if allsame else '有 SQL 差异 ⇒ 待核(重建冻结池或如实报告)'))
EOF
tail -1 $E/rerun_identity.log >> $E/run.log
if grep -q "沿用 e313b" $E/rerun_identity.log; then setsid nohup bash $E/p3_run.sh > $E/driver_p3.log 2>&1 < /dev/null & fi
echo "P0b 完成 $(date +%m-%d_%H:%M)" >> $E/run.log
