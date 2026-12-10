#!/usr/bin/env python3
"""e285 诊断:严格版改对 / 改错的轮,重放检索(同库允许 + strict 过滤,与运行时同逻辑),看示例里有没有"近乎答案"
(示例 gold 与目标 gold 骨架相同且用表集合相同)。另报基线(同库排除)下同一指标。"""
import json, os, re, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e278_train_testsuite')]
from mtsql.common import bootstrap_paths; bootstrap_paths()
import mtsql.planning.transition as TR
from mtsql.data.loader import load_dialogues
import tsjudge as TJ
import sqlglot
from sqlglot import exp
TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')
nz = lambda s: ' '.join((s or '').lower().split()).rstrip(';').strip()
tk = lambda s: set(re.findall(r'[a-z0-9]+', (s or '').lower()))


def tabs(s):
    try: return frozenset(t.name.lower() for t in sqlglot.parse_one(s.replace('"', "'"), read='sqlite').find_all(exp.Table))
    except Exception: return frozenset()


def near(a, b): return TR.skeletonize(a).lower() == TR.skeletonize(b).lower() and tabs(a) == tabs(b)


def main():
    L = lambda r: {f"{t['dialog_id']}|{t['turn_id']}": t for t in map(json.loads, open(os.path.join(REPO, f'src/runs/{r}/traces.jsonl')))}
    B, X = L('e284_base'), L('e285_strict')
    keys = [k for k in B if not k.endswith('|0')]
    jobs = sorted({(T[k]['pred_sql'] or '', T[k]['gold'], T[k]['db_id']) for T in (B, X) for k in keys})
    with ProcessPoolExecutor(20) as ex: OK = {a: r[1] for a, r in ex.map(TJ.judge, jobs, chunksize=8)}
    ok = lambda T, k: OK[(T[k]['pred_sql'] or '', T[k]['gold'], T[k]['db_id'])]
    D = load_dialogues('sparc', 'train'); I = json.load(open(os.path.join(REPO, 'src/experiments/e147_train_mirror/mirror_ids.json')))
    idx = TR.TransitionIndex('sparc'); c = Counter()
    for k in keys:
        a, b = ok(B, k), ok(X, k)
        tag = '改对' if b and not a else '改错' if a and not b else '都对' if a else '都错'
        did, tid = map(int, k.split('|')); d = D[I[did]]; it = d['interaction']
        qs = {nz(t['utterance']) for t in it}; ss = {nz(t['query']) for t in it}; qt = [tk(x) for x in qs]
        TR._TLS.exclude_db = None; TR._TLS.partition = None
        ex = idx.retrieve(it[tid]['utterance'], 36, prev_q=it[tid - 1]['utterance'])
        ex = [e for e in ex if not (nz(e['cur_q']) in qs or nz(e['prev_q']) in qs or nz(e['cur_sql']) in ss or any(len(tk(e['cur_q']) & q) / max(len(tk(e['cur_q']) | q), 1) >= 0.5 for q in qt))][:6]
        TR._TLS.exclude_db = d['database_id']
        ex0 = idx.retrieve(it[tid]['utterance'], 6, prev_q=it[tid - 1]['utterance'])
        g = it[tid]['query']
        c[(tag, '严格版示例含近乎答案')] += any(near(e['cur_sql'], g) for e in ex); c[(tag, 'n')] += 1
        c[(tag, '基线示例含近乎答案')] += any(near(e['cur_sql'], g) for e in ex0)
    for tag in ('改对', '改错', '都对', '都错'):
        n = c[(tag, 'n')]
        if n: print(f'{tag} {n} 轮:严格版示例含近乎答案 {100*c[(tag, "严格版示例含近乎答案")]/n:.1f}% | 基线示例含近乎答案 {100*c[(tag, "基线示例含近乎答案")]/n:.1f}%')


if __name__ == '__main__':
    main()
