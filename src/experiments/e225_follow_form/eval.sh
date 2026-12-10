#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e225_follow_form
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
export PYTHONPATH=src:.
$PY src/experiments/e193_baserate/labels.py train e225_P,e225_F3 2>&1 | tail -1
cp src/experiments/reserve_pool/chan_eval.json src/experiments/reserve_pool/chan_eval.json.bak_e225
for x in e225d_F3 e225d_fixed; do $PY src/experiments/reserve_pool/chan_eval.py src/runs/$x > /dev/null 2>&1; done
$PY - <<'PYEOF' | tee $E/single.log
import json
ND = json.load(open('src/experiments/e193_baserate/nd_labels_train.json'))
K = sorted({tuple(k.split('|')[1:]) for k in ND if k.startswith('e216_e055fp_firstA|')})
def sq(r): return {(str(t['dialog_id']), str(t['turn_id'])): t['pred_sql'] for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))}
def rep(name, ok, keys, a, b):
    fi = [k for k in keys if int(k[1]) == 0]; fo = [k for k in keys if int(k[1]) > 0]
    acc = lambda r, ks: 100 * sum(ok(r, k) for k in ks) / len(ks)
    w = lambda ks: sum(ok(b, k) and not ok(a, k) for k in ks); l = lambda ks: sum(ok(a, k) and not ok(b, k) for k in ks)
    print(f'{name:<24} 首轮 {acc(a,fi):.2f}→{acc(b,fi):.2f}({w(fi)}/{l(fi)})  追问 {acc(a,fo):.2f}→{acc(b,fo):.2f}({w(fo)}/{l(fo)})  全量 {acc(a,keys):.2f}→{acc(b,keys):.2f}')
okt = lambda r, k: ND.get(f'{r}|{k[0]}|{k[1]}', False)
A = sq('e216_e055fp_firstA')
print('## train(对 e216A;引擎已核验)')
for v in ('P', 'F3'):
    X = sq(f'e225_{v}'); print(f'   首轮 SQL 与 e216A 不同:{sum(1 for k in A if k[1] == "0" and A[k] != X[k])} 轮')
    rep(f'e055fp {v}', okt, K, 'e216_e055fp_firstA', f'e225_{v}')
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
keys = [(str(t), str(r['turn_id'])) for t, r in enumerate(R)]
okd = lambda r, k: bool(CH[r]['ts'].get(k[0], False))
print('## dev(对 e215d)')
for v in ('F3', 'fixed'): rep(f'e055fp {v}', okd, keys, 'e215d_e055fp_lessonfirst', f'e225d_{v}')
rep('e055fp 随机(e224d_P)', okd, keys, 'e215d_e055fp_lessonfirst', 'e224d_P')
PYEOF
echo "=== 完成"
