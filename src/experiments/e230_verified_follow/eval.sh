#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
exec 9>/data/fxy/.chan_eval.lock; flock 9
E=src/experiments/e230_verified_follow
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112; mkdir -p $OUT $E/out
export PYTHONPATH=src:.
$PY src/experiments/e193_baserate/labels.py train e230_V1 2>&1 | tail -1
cp src/experiments/reserve_pool/chan_eval.json src/experiments/reserve_pool/chan_eval.json.bak_e230
for x in e230d_V1 e230d_V0; do $PY src/experiments/reserve_pool/chan_eval.py src/runs/$x > /dev/null 2>&1; done
$PY - <<'PYEOF' | tee $E/single.log
import json, sys
sys.path[:0] = ['.', 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import mtsql.gen.structured as S
B = 'src/experiments/e226_follow_reflect/bank_final.jsonl'
ND = json.load(open('src/experiments/e193_baserate/nd_labels_train.json'))
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
RI = {(str(r['dialog_id']), r['turn_id']): str(i) for i, r in enumerate(R)}
def fired(run, v):
    T = {(t['dialog_id'], t['turn_id']): t for t in map(json.loads, open(f'src/runs/{run}/traces.jsonl'))}
    K = f'src/experiments/e230_verified_follow/bank_{v}.jsonl'
    return {k for k, t in T.items() if k[1] > 0 and S._ctx_lesson_block(B, t['db_id'], T[(k[0], k[1] - 1)]['question'], t['question'], T[(k[0], k[1] - 1)]['pred_sql'], 3, K)}
def rep(name, ok, keys, a, b, F):
    fo = [k for k in keys if k[1] > 0]; ff = [k for k in fo if k in F]
    acc = lambda r, ks: 100 * sum(ok(r, k) for k in ks) / max(len(ks), 1)
    w = lambda ks: sum(ok(b, k) and not ok(a, k) for k in ks); l = lambda ks: sum(ok(a, k) and not ok(b, k) for k in ks)
    print(f'{name:<14} 追问 {acc(a,fo):.2f}→{acc(b,fo):.2f}({w(fo)}/{l(fo)})  开火轮 {len(ff)}:{w(ff)}/{l(ff)}  未开火轮(历史变化):{w([k for k in fo if k not in F])}/{l([k for k in fo if k not in F])}')
T0 = [json.loads(l) for l in open('src/runs/e216_e055fp_firstA/traces.jsonl')]
kt = [(t['dialog_id'], t['turn_id']) for t in T0]
rep('train V1', lambda r, k: ND.get(f'{r}|{k[0]}|{k[1]}', False), kt, 'e216_e055fp_firstA', 'e230_V1', fired('e230_V1', 'V1'))
kd = [(str(r['dialog_id']), r['turn_id']) for r in R]
for v in ('V1', 'V0'):
    rep(f'dev {v}', lambda r, k: bool(CH[r]['ts'].get(RI[k], False)), kd, 'e215d_e055fp_lessonfirst', f'e230d_{v}', fired(f'e230d_{v}', v))
PYEOF
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
B=src/experiments/e224_follow_context/out/pred_e224sboth_X.sql
for v in V1 V0; do
  echo "=== $(date +%H:%M:%S) e230$v(换 e224sboth 的 e055 槽)"
  X="0=e230d_$v,1=e139_plan2,2=e139_edit,3=e224d_e170_fix,4=e139_e005,5=e179d_opfirst_a7,6=e142_chainrw_bankv2,7=e224d_compedit_fix"
  ROUTE_SRC=det TAG=e230$v $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$X" --y "$Y" > $E/stack_$v.log 2>&1
  cp $OUT/pred_e230${v}_X.sql $E/out/
  $PY src/experiments/e160_shape_values/compare_h1.py $B $E/out/pred_e230${v}_X.sql e230$v 2>&1 | grep -v "Warning\|it/s\]"
  $PY src/experiments/e182_e170_a7/im_boot.py $B $E/out/pred_e230${v}_X.sql "e230$v vs e224sboth" 2>&1 | grep -v -i warn
done
echo "=== 完成"
