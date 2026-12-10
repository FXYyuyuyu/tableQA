#!/usr/bin/env python3
"""e111 阶段 0b(零模型):dev 上用生成器 v2 重建 X 团间成对的区分实例,与 e107 v1 比较覆盖、形态与忠实度。

--pool anchor = 基准「旧池 6·锚 r8b」(默认);old = 旧池 6(G4 复核用)。
可靠形态(阶段 0 固定,不再改):一侧为空 & 实例 ≤2 行 & 分歧不含投影 / 聚合分组。
gold 与 test-suite 判定只用于测量;写出的成对文件里 view_g / *_eq_gold / tw / tr 不进入任何提示。
"""
import argparse, json, os, sys
import numpy as np
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(EXP, 'e105_vote_refine'), os.path.join(EXP, 'e107_distinguish'), HERE]
from common import NT, DB, SQL, TS, GOLD, QUES, DLG, TURN, OLD8B, OLD, pick, rep
from diagnose import feats, diff_dims
import instgen as G

POOLS = {'anchor': OLD8B, 'old': OLD}
KEY = {(int(DLG[t]), int(TURN[t])): t for t in range(NT)}


def reliable(p):
    return p['one_empty'] and p['rows'] <= 2 and not ({'投影差异', '聚合/分组差异'} & set(p['dims']))


def make_tasks(pool):
    picks = [pick(pool, t) for t in range(NT)]
    tasks = []
    for t in range(NT):
        k, best, g = picks[t]
        if not g or len(g) < 2:
            continue
        others = sorted((s for s in g if s != best), key=lambda s: (-len(g[s]), min(g[s])))
        w, r = pool[k], pool[rep(pool, t, g[others[0]])]
        pt = KEY.get((int(DLG[t]), int(TURN[t]) - 1))
        fw, fr = feats(SQL[w][t]), feats(SQL[r][t])
        fp = feats(SQL[pool[picks[pt][0]]][pt]) if pt is not None else None
        dims, dcols = diff_dims(fw, fr, fp)
        tables = sorted(set(fw['tables'] if fw else ()) | set(fr['tables'] if fr else ()))
        prev = sorted((x for x in range(NT) if DLG[x] == DLG[t] and TURN[x] < TURN[t]), key=lambda x: TURN[x])
        tasks.append(dict(key=str(t), t=t, db=DB[t], w=w, r=r, sql_w=SQL[w][t], sql_r=SQL[r][t], gold=GOLD[t],
                          votes=len(g[best]), scope=len(g[best]) <= len(pool) // 2, dims=dims, dcols=sorted(dcols),
                          tables=tables, history=[QUES[x] for x in prev], question=QUES[t],
                          tw=bool(TS[w][t]), tr=bool(TS[r][t])))
    return tasks


def work(task):
    res = G.search(task['db'], task['sql_w'], task['sql_r'], dcols=task['dcols'], tables=task['tables'] or None,
                   seed=task['t'])
    out = {k: v for k, v in task.items() if k not in ('gold',)}
    out['ok'] = res['ok']
    if not res['ok']:
        out['why'] = res['why']
        return out
    sw, sr, sg = (G.exec_on_instance(res, s) for s in (task['sql_w'], task['sql_r'], task['gold']))
    out.update(inst=res['inst'], view_w=res['view_a'], view_r=res['view_b'], view_g=G.view_on_instance(res, task['gold']),
               rows=res['rows'], one_empty=res['one_empty'], fk=res['fk'], nulls=res['nulls'], n_found=res['n_found'],
               any_one_empty=res['any_one_empty'], secs=res['secs'],
               r_eq_gold=bool(sg is not None and sg == sr), w_eq_gold=bool(sg is not None and sg == sw))
    out['reliable'] = reliable(out)
    return out


def summarize(name, rr):
    dec = [x for x in rr if x['tw'] != x['tr']]
    fd = [x for x in dec if x['ok']]
    if not dec:
        return
    faith = [x for x in fd if (x['tr'] and x['r_eq_gold'] and not x['w_eq_gold']) or (x['tw'] and x['w_eq_gold'] and not x['r_eq_gold'])]
    print(f'  {name}:成对 {len(rr)},找到 {sum(x["ok"] for x in rr)} | 决定性 {len(dec)}(异议方对 {sum(x["tr"] for x in dec)}),'
          f'找到 {len(fd)} | 一侧为空 {sum(x["one_empty"] for x in fd)} / ≤2 行 {sum(x["rows"] <= 2 for x in fd)} / '
          f'**可靠形态 {sum(x["reliable"] for x in fd)}**(其中异议方对 {sum(x["reliable"] and x["tr"] for x in fd)})'
          f' | 忠实(对的一方与 gold 一致、错的不一致){len(faith)}/{len(fd)}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', choices=list(POOLS), default='anchor')
    a = ap.parse_args()
    tasks = make_tasks(POOLS[a.pool])
    print(f'【阶段 0b · {a.pool}】X 团间成对 {len(tasks)}(部署范围 ≤{len(POOLS[a.pool]) // 2} 票 {sum(x["scope"] for x in tasks)})', flush=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        res = list(ex.map(work, tasks, chunksize=2))
    print('\n生成器 v2:')
    summarize('部署范围', [x for x in res if x['scope']])
    summarize('全部轮', res)
    print('  未找到原因:', dict(Counter(x['why'] for x in res if not x['ok'])),
          '| 用时中位', np.median([x['secs'] for x in res if x['ok']]), 's')
    if a.pool == 'anchor':
        v1 = {x['t']: x for x in json.load(open(os.path.join(HERE, 'stage0_items.json'), encoding='utf-8'))}
        print('\n同一批成对 · e107 生成器 v1(决定性对):')
        for name, f in (('部署范围', lambda x: x['scope']), ('全部轮', lambda x: True)):
            dec = [v1[x['t']] for x in res if f(x) and x['tw'] != x['tr']]
            fd = [x for x in dec if x['found']]
            one = [x for x in fd if min(x['w_rows'], x['r_rows']) == 0]
            rel = [x for x in one if x['inst_rows'] <= 2 and not ({'投影差异', '聚合/分组差异'} & set(x['dims']))]
            print(f'  {name}:决定性 {len(dec)},找到 {len(fd)} | 一侧为空 {len(one)} / ≤2 行 {sum(x["inst_rows"] <= 2 for x in fd)} / '
                  f'可靠形态 {len(rel)}(其中异议方对 {sum(x["tr"] for x in rel)})')
        moved = Counter()
        for x in res:
            if x['tw'] != x['tr'] and x['ok'] and v1[x['t']]['found']:
                o = v1[x['t']]
                o_rel = min(o['w_rows'], o['r_rows']) == 0 and o['inst_rows'] <= 2 and not ({'投影差异', '聚合/分组差异'} & set(o['dims']))
                moved[(o_rel, x['reliable'])] += 1
        print('  决定性对形态迁移(v1 可靠, v2 可靠):', dict(moved))
    out = os.path.join(HERE, f'pairs_v2_{a.pool}.jsonl')
    with open(out, 'w', encoding='utf-8') as f:
        for x in res:
            if x['ok']:
                f.write(json.dumps(x, ensure_ascii=False) + '\n')
    print('写出', out)
