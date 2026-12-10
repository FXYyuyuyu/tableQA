#!/usr/bin/env python3
"""e288 诊断:合成示例改对 / 改错的轮,提交与 gold 的成分差类别(只差投影 / 其他);改错轮里提交是否"照搬了合成示例的写法"
(提交与某个合成示例骨架相同);合成示例自身质量抽样指标(硬编码 id 比例、集合语义可疑)。"""
import json, os, re, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e278_train_testsuite'), os.path.join(REPO, 'src/experiments/e248_ops_check')]
sys.argv = sys.argv[:1] + ['train']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import tsjudge as TJ
import opdiff as O
import mtsql.planning.transition as TR
TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')
E = os.path.join(REPO, 'src/experiments/e288_synth_samedb')


def comps(a, b):
    L = O.diff(O.comp(a), O.comp(b)) or set()
    return {x.rstrip('+-~') for x in L} - {'SAME'}


def main():
    L = lambda r: {f"{t['dialog_id']}|{t['turn_id']}": t for t in map(json.loads, open(os.path.join(REPO, f'src/runs/{r}/traces.jsonl')))}
    B, X = L('e284_base'), L('e288_synth')
    keys = sorted(B)
    jobs = sorted({(T[k]['pred_sql'] or '', T[k]['gold'], T[k]['db_id']) for T in (B, X) for k in keys})
    with ProcessPoolExecutor(20) as ex: OK = {a: r[1] for a, r in ex.map(TJ.judge, jobs, chunksize=8)}
    ok = lambda T, k: OK[(T[k]['pred_sql'] or '', T[k]['gold'], T[k]['db_id'])]
    SB = {}
    for l in open(f'{E}/synth_train.jsonl'):
        x = json.loads(l)
        if x['kind'] != 'none': SB.setdefault(x['db'], []).append(x)
    sk = lambda s: TR.skeletonize(s or '').lower()
    c = Counter()
    for k in keys:
        a, b = ok(B, k), ok(X, k)
        if a == b: continue
        tag = '改对' if b else '改错'
        t = X[k] if not b else B[k]                  # 错的那一方
        d = comps(t['gold'], t['pred_sql'] or '')
        c[(tag, '错方只差投影' if d <= {'S', 'A'} else '错方其他成分差')] += 1
        if tag == '改错':
            c[(tag, '提交与某合成示例骨架相同')] += any(sk(x['cur_sql']) == sk(X[k]['pred_sql']) for x in SB.get(X[k]['db_id'], []))
            c[(tag, 'n')] += 1
    for k_, v in sorted(c.items()): print(' ', k_, v)
    allx = [x for v in SB.values() for x in v]
    hard = sum(bool(re.search(r'(?i)\b\w*id\s*=\s*\d+', x['cur_sql'])) for x in allx)
    print(f'合成示例 {len(allx)} 条:WHERE 里直接写 "…id = 数字" 的 {hard}({100*hard/len(allx):.1f}%)')


if __name__ == '__main__':
    main()
