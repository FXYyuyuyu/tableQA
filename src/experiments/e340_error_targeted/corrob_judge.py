#!/usr/bin/env python3
"""e340:判 corrob_<ds>.jsonl 的重推是否复现 gold(原库执行结果相同 = EX)。输出 corrob_<ds>.json(transition._dk 键 → n_ex, n_unknown)。
CoSQL 再对照 e328 人工标签(T=gold 对且胜者错,G=gold 错)看过滤器的精度。用法:corrob_judge.py <sparc|cosql>"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO); sys.path[:0] = [REPO, 'src', 'src/experiments/e278_train_testsuite']
from mtsql.planning.transition import _dk
import tsjudge as TJ
from eval.exec_eval import postprocess, remove_distinct, result_eq, quick_rej
E = 'src/experiments/e340_error_targeted'


def judge_ex(a):
    """原库判定；宽结果的列置换可能组合爆炸，无法速判时返回 None。"""
    sql, gold, db = a
    if not (sql or '').strip(): return a, False
    try:
        p, g = remove_distinct(postprocess(sql)), remove_distinct(postprocess(gold))
        orig = os.path.join(REPO, 'data', 'sparc', 'database', db, db + '.sqlite')
        rp, rg = TJ.run(orig, p), TJ.run(orig, g)
        if rp is None or rg is None: return a, False
        if rp == rg: return a, True
        if len(rp) != len(rg): return a, False
        if not rp: return a, True
        if len(rp[0]) != len(rg[0]): return a, False
        ordered = 'order by' in g.lower()
        if len(rp[0]) > 5:
            return a, None if quick_rej(rp, rg, ordered) else False
        return a, result_eq(rp, rg, ordered)
    except Exception:
        return a, None


def main(ds):
    R = [json.loads(l) for l in open(f'{E}/corrob_{ds}.jsonl')]
    jobs = sorted({(s, x['gold'], x['db']) for x in R for s in x['sqls'] if s})
    with ProcessPoolExecutor(8) as ex: V = dict(ex.map(judge_ex, jobs, chunksize=16))
    out = {}; c = Counter(); per = Counter(); unknown = 0
    for x in R:
        ex_ = [V[(s, x['gold'], x['db'])] if s else False for s in x['sqls']]
        n_ex = sum(b is True for b in ex_); n_unknown = sum(b is None for b in ex_)
        out[_dk(x['q'], x['gold'])] = dict(key=x['key'], n_ex=n_ex, n_unknown=n_unknown)
        c[n_ex] += 1; unknown += bool(n_unknown)
        for k, b in enumerate(ex_): per[k] += b is True
    json.dump(out, open(f'{E}/corrob_{ds}.json', 'w'), ensure_ascii=False)
    n = len(R); drop = sum(v['n_ex'] == 0 and v['n_unknown'] == 0 for v in out.values())
    print(f'{ds} {n} 轮:复现 gold 的视图数分布 {sorted(c.items())};0 个视图复现且无不确定(待审){drop}({100 * drop / n:.1f}%);宽结果待核 {unknown};各视图复现率 ' + ' '.join(f'{100 * per[k] / n:.1f}' for k in range(4)), flush=True)
    if ds == 'cosql':
        L = json.load(open('src/experiments/e328_im_audit/labels.json')); byk = {tuple(map(str, v['key'])): v for v in out.values()}
        lab = defaultdict(Counter)
        for f, sec in (('has_right.txt', 'has'), ('no_right.txt', 'none35')):
            for m in re.finditer(r'##### \[(\d+)\] did=(\d+) 轮 (\d+)/\d+', open(f'src/experiments/e328_im_audit/{f}').read()):
                i, did, j = int(m.group(1)), m.group(2), int(m.group(3)) - 1
                g = 'T' if i in L[sec].get('T', []) else ('G' if i in L[sec].get('G', []) else '习惯')
                v = byk.get((did, str(j)))
                lab[g]['未覆盖(e055fp 全量已答对)' if v is None else ('复现' if v['n_ex'] else ('待核' if v['n_unknown'] else '未复现'))] += 1
        print('  e328 人工标签对照:', {k: dict(v) for k, v in lab.items()}, flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
