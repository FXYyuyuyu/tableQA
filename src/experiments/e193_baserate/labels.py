#!/usr/bin/env python3
"""e193:官方口径(删 DISTINCT)的逐链逐轮标签缓存(原库执行;dev 另有官方 TS)。之后 train 上的一切评估用它。
输出 nd_labels_<split>.json:{"链|段|轮": bool};任意额外运行目录可用 --runs 追加(按 traces.jsonl)。"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e187_answer_type', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band',
                'src/experiments/e147_train_mirror', 'src/experiments/e184_sync_gate', 'src/experiments/e193_baserate']
from transform_probe import canon
import nodistinct as N


def build(split, extra_runs=()):
    from upper import load
    keys, OK, SIG, FORM, META, SQ, pool = load(split)
    items = {(n, k): SQ[(n, k)] for n in pool for k in keys}
    for r in extra_runs:
        for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); k = (str(t['dialog_id']), int(t['turn_id']))
            if k in META: items[(r, k)] = t['pred_sql'] or ''
    jobs = sorted({(s, META[k]['db']) for (n, k), s in items.items()} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=24) as ex: R = {a: (canon(r) if r is not None else None) for a, r in ex.map(N.job, jobs, chunksize=64)}
    out = {}
    for (n, k), s in items.items():
        p, g = R[(s, META[k]['db'])], R[(META[k]['gold'], META[k]['db'])]
        out[f'{n}|{k[0]}|{k[1]}'] = bool(p is not None and g is not None and p == g)
    return out


if __name__ == '__main__':
    split = sys.argv[1]; extra = sys.argv[2].split(',') if len(sys.argv) > 2 and sys.argv[2] else []
    L = build(split, extra)
    fn = f'src/experiments/e193_baserate/nd_labels_{split}.json'
    old = json.load(open(fn)) if os.path.exists(fn) else {}
    old.update(L); json.dump(old, open(fn, 'w'), ensure_ascii=False)
    print(split, len(L), '条标签')
