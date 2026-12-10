#!/bin/bash
# e221 评估:train 对 e216_e055fp_firstA(官方口径标签),dev 对 e215d(chan_eval TS);dev 追问不降者进完整栈(换 e215 的 e055 槽)
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e221_follow_lesson
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
export PYTHONPATH=src:.
# $PY src/experiments/e193_baserate/labels.py train e221_e055fp_F0b,e221_e055fp_F1,e221_e055fp_F2 2>&1 | tail -1
# cp src/experiments/reserve_pool/chan_eval.json src/experiments/reserve_pool/chan_eval.json.bak_e221
for x in e221d_e055fp_F0b e221d_e055fp_F1 e221d_e055fp_F2; do $PY src/experiments/reserve_pool/chan_eval.py src/runs/$x > /dev/null 2>&1; done
$PY - <<'PYEOF' | tee $E/single.log
import json
ND = json.load(open('src/experiments/e193_baserate/nd_labels_train.json'))
K = sorted({tuple(k.split('|')[1:]) for k in ND if k.startswith('e216_e055fp_firstA|')})
def rep(name, ok, keys, a, b):
    fi = [k for k in keys if int(k[1]) == 0]; fo = [k for k in keys if int(k[1]) > 0]
    acc = lambda r, ks: 100 * sum(ok(r, k) for k in ks) / len(ks)
    w = lambda ks: sum(ok(b, k) and not ok(a, k) for k in ks); l = lambda ks: sum(ok(a, k) and not ok(b, k) for k in ks)
    print(f'{name:<34} 首轮 {acc(a,fi):.2f}→{acc(b,fi):.2f}  追问 {acc(a,fo):.2f}→{acc(b,fo):.2f}({w(fo)}/{l(fo)})  全量 {acc(a,keys):.2f}→{acc(b,keys):.2f}({w(keys)}/{l(keys)})')
okt = lambda r, k: ND.get(f'{r}|{k[0]}|{k[1]}', False)
print('## train(镜像集,对首轮-only e216A)')
for v in ('F0b', 'F1', 'F2'): rep(f'e055fp {v}', okt, K, 'e216_e055fp_firstA', f'e221_e055fp_{v}')
rep('e055fp e218 原追问库(参照)', okt, K, 'e216_e055fp_firstA', 'e218_e055fp_followbank')
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
keys = [(str(t), str(r['turn_id'])) for t, r in enumerate(R)]
okd = lambda r, k: bool(CH[r]['ts'].get(k[0], False))
print('## dev(对 e215d 首轮-only)')
for v in ('F0b', 'F1', 'F2'): rep(f'e055fp {v}', okd, keys, 'e215d_e055fp_lessonfirst', f'e221d_e055fp_{v}')
rep('e055fp e218 原追问库(参照)', okd, keys, 'e215d_e055fp_lessonfirst', 'e218d_e055fp_followbank')
PYEOF
echo "=== 单链完成"
