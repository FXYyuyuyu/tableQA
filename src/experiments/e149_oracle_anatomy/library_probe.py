#!/usr/bin/env python3
"""e149-D:dev 上已跑过的约 60 个通道作为"现成候选库",看谁能救回现役 8 条全错的轮(零模型调用)。

判对 = chan_eval 中的官方 test-suite 标签。对每个库外通道:
  - 救回:现役 8 条全错、该通道答对的轮数,并按缺口拆——首轮 / 纯级联(上一轮 8 条也全错)/ 上文可得(上一轮有人对);
  - 新答案:原库执行结果不同于现役 8 条所有答案的轮数(每轮)及其答对比例(可选性代理);
  - 与现役 8 条的同错率(错误去相关程度)。
最后贪心加入 3 个库外通道,看 oracle 能涨多少。描述性测量,不做任何选择或调参。
"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anatomy as A
from transform_probe import canon

CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
T = len(R)
POOL = [A.DEV[n] for n in A.NM]
LIB = [c for c in CH if c not in POOL]
KEY = [(str(r['dialog_id']), int(r['turn_id'])) for r in R]
IDX = {k: t for t, k in enumerate(KEY)}
ts = lambda c, t: bool(CH[c]['ts'].get(str(t), False))
sql = lambda c, t: CH[c]['sql'].get(str(t), '') or ''


def run(a):
    s, db = a
    e = A.E.executor.run(s or '', db)
    return a, (None if e.status != 'ok' else canon([tuple(r) for r in e.rows]))


def main():
    jobs = sorted({(sql(c, t), R[t]['db_id']) for c in POOL + LIB for t in range(T)})
    with ProcessPoolExecutor(max_workers=20) as ex: CAN = dict(ex.map(run, jobs, chunksize=64))
    pool_ok = [any(ts(c, t) for c in POOL) for t in range(T)]
    pool_ans = [{CAN[(sql(c, t), R[t]['db_id'])] for c in POOL} for t in range(T)]
    prev = lambda t: IDX.get((KEY[t][0], KEY[t][1] - 1))
    AW = [t for t in range(T) if not pool_ok[t]]
    bucket = {}
    for t in AW:
        p = prev(t)
        bucket[t] = '首轮' if p is None else ('纯级联' if not pool_ok[p] else '上文可得')
    nb = {b: sum(v == b for v in bucket.values()) for b in ('首轮', '纯级联', '上文可得')}
    print(f'现役 8 条 pass@8 {100*sum(pool_ok)/T:.2f};全错 {len(AW)} 轮 = 首轮 {nb["首轮"]} / 纯级联 {nb["纯级联"]} / 上文可得 {nb["上文可得"]}')
    rows = []
    for c in LIB:
        res = [t for t in AW if ts(c, t)]
        by = {b: sum(bucket[t] == b for t in res) for b in nb}
        new = [t for t in range(T) if CAN[(sql(c, t), R[t]['db_id'])] is not None
               and CAN[(sql(c, t), R[t]['db_id'])] not in pool_ans[t]]
        prec = sum(ts(c, t) for t in new) / max(len(new), 1)
        wrong_c = [t for t in range(T) if not ts(c, t)]
        same = sum(1 for t in wrong_c if not pool_ok[t]) / max(len(wrong_c), 1)
        rows.append((c, float(CH[c]['qm']), len(res), by, len(new) / T, prec, same))
    rows.sort(key=lambda r: -r[2])
    print(f'\n{"库外通道":<30}{"单链":>6}{"救回":>5}{"首轮":>5}{"纯级联":>6}{"上文可得":>8}{"新答案/轮":>9}{"新答案精度":>10}{"其错误中池也全错":>14}')
    for c, q, n, by, nn, pr, sm in rows[:25]:
        print(f'{c:<30}{q:>6.2f}{n:>5}{by["首轮"]:>5}{by["纯级联"]:>6}{by["上文可得"]:>8}{nn:>9.2f}{100*pr:>9.1f}%{100*sm:>13.1f}%')
    # 贪心加入 3 条
    cur = set(t for t in range(T) if pool_ok[t]); chosen = []
    for _ in range(3):
        best = max((c for c in LIB if c not in chosen), key=lambda c: sum(1 for t in AW if t not in cur and ts(c, t)))
        gain = [t for t in AW if t not in cur and ts(best, t)]
        chosen.append(best); cur |= set(gain)
        print(f'  贪心 +{best:<28} 救回 {len(gain):>3}  oracle → {100*len(cur)/T:.2f}')
    allres = {t for t in AW if any(ts(c, t) for c in LIB)}
    print(f'  全部 {len(LIB)} 个库外通道合计救回 {len(allres)} 轮(oracle 上限 {100*(sum(pool_ok)+len(allres))/T:.2f});'
          + ' 按缺口 ' + ' / '.join(f'{b} {sum(bucket[t]==b for t in allres)}/{nb[b]}' for b in nb))


if __name__ == '__main__':
    main()
