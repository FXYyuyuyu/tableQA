#!/usr/bin/env python3
"""e167-B:同宿主"形状版 vs 原版"改了答案时,按改动分量(host SQL → variant SQL 的结构差)统计改对/改错(train 镜像,全部轮)。
若某分量上改对 ≫ 改错,可做"槽内合并":只在变体与宿主仅差该分量时采用变体(零 GPU,确定性)。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e147_train_mirror', 'src/experiments/e163_first_error', 'src/experiments/e167_band_anatomy']
import anatomy as A
from transform_probe import canon, run
from repair_mirror import rep
from band import diff

V = {'e057+形状': ('e160_shape', 'e057首轮池'), 'e055+形状': ('e160_shape_e055fp', 'e055首轮池'), 'e005+形状': ('e160_shape_e005', 'e005'),
     'e007+形状': ('e160_shape_e007', 'e007'), '编辑词表+形状': ('e160_shape_compedit', '编辑词表'),
     '两步规划+形状': ('e167_shape_plan2', '两步规划'), '编辑式+形状': ('e167_shape_edit', '编辑式'), '链式改写v2+形状': ('e167_shape_chainrw', '链式改写v2')}


def main():
    keys, META, SQL, _ = A.load('train')
    S = {}
    for v, (rn, host) in list(V.items()):
        p = f'src/runs/{rn}/traces.jsonl'
        if not os.path.exists(p) or sum(1 for _ in open(p)) < len(keys): V.pop(v); continue
        d = {}
        for l in open(p, encoding='utf-8'):
            t = json.loads(l); d[(str(t['dialog_id']), int(t['turn_id']))] = t
        with ProcessPoolExecutor(max_workers=16) as ex:
            res = dict(ex.map(rep, [(k, (d[k]['pred_sql'] or '').strip(), META[k]['db']) for k in keys], chunksize=32))
        for k in keys: S[(v, k)] = res[k]
    jobs = sorted({(S[a], META[a[1]]['db']) for a in S} | {(SQL[(n, k)], META[k]['db']) for n in A.NM for k in keys} |
                  {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    CAN = {a: canon(r) for a, r in RAW.items()}
    def ok(s, k):
        g = (META[k]['gold'], META[k]['db']); c = CAN.get((s, META[k]['db']))
        if c is None or c != CAN[g]: return False
        return canon(RAW[(s, META[k]['db'])], True) == canon(RAW[g], True) if 'order by' in META[k]['gold'].lower() else True
    for v, (_, host) in V.items():
        T = defaultdict(lambda: [0, 0, 0])      # 分量组合 -> [改对, 改错, 都错换错]
        for k in keys:
            h, s = SQL[(host, k)], S[(v, k)]
            if CAN.get((h, META[k]['db'])) == CAN.get((s, META[k]['db'])): continue
            comp = '+'.join(sorted(diff(h, s)))
            oh, os_ = ok(h, k), ok(s, k)
            T[comp][0 if (os_ and not oh) else (1 if (oh and not os_) else 2)] += 1
        tot = [sum(x[i] for x in T.values()) for i in range(3)]
        print(f'\n## {v}(宿主 {host}):改变答案 {sum(tot)} 轮,改对 {tot[0]} / 改错 {tot[1]} / 错换错 {tot[2]}')
        for c, (a, b, e) in sorted(T.items(), key=lambda x: -sum(x[1][:2]))[:8]:
            print(f'   {c:<28} 改对 {a:>3} / 改错 {b:>3}  (错换错 {e})')


if __name__ == '__main__':
    main()
