#!/usr/bin/env python3
"""e316 C2 改设计(零 GPU,离线精确):"共享并对冲" —— 每条链同时保留两条轨迹:同步轨迹(上一轮偏离强多数时把上一轮 SQL 换成共识,= 现 C2)
与独立轨迹(从不替换);投票时 16 个候选,每条链两条轨迹各半票(两条同结果 = 整票)。
同步轨迹与独立轨迹都是已有运行的精确实现 ⇒ 离线评估就是在线结果;额外成本 = 同步运行中真正生成(非复用)的链-轮占比。
规则在 train 上定(只有平票取向一个自由度:同步优先 / 独立优先),dev / CoSQL / 4B / SC 只检验一次。复刻栈 sel.select(不剪枝)。"""
import json, os, sys
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path.insert(0, os.path.join(REPO, 'src/experiments/e316_paper_runs'))
import p0_core as P
S, ES = P.S, P.ES
EMPTY = 'src/experiments/e316_paper_runs/empty_route.jsonl'
D8 = P.runs('dev', False); RB = ['e316r_' + x for x in D8[:7]] + ['e312d_p7']
CF = ['e316c_' + x for x in ['e055fp_lesson', 'plan2', 'edit', 'e170fix', 'e005', 'a7', 'chainrw', 'compedit']]
CP = ['e316c_' + x for x in ['p0', 'plan2', 'edit', 'p3', 'e005', 'p5', 'chainrw', 'compedit']]
# (名, 独立运行, 独立缓存标签, 同步运行, 同步缓存标签, 路由)
SET = [('train 镜像', list(S.CH['train']), 'e316n', ['e247t5_' + c for c in S.CH['train']], None, None),
       ('SParC dev 重建', RB, 'e316dc_all', ['e316rs_' + r for r in RB], 'e316rbs', P.ROUTE),
       ('SParC dev e313b', D8, 'e316ns', ['e313b_' + r for r in D8], 'e313b', P.ROUTE),
       ('CoSQL 冻结', CF, 'e316cns', ['e316cs_' + r for r in CF], 'e316cfz', EMPTY),
       ('CoSQL 纯范式', CP, 'e316cpn', ['e316cps_' + r for r in CP], 'e316cps', EMPTY),
       ('4B SParC dev', ['q4bf_' + x for x in D8], 'e316p4_q4b', ['q4bfs_q4bf_' + x for x in D8], 'e316q4bsy', EMPTY),
       ('SC@8 SParC', [f'e316sc_s{k}' for k in range(8)], 'e316sci', [f'e316scy_s{k}' for k in range(8)], 'e316scy', EMPTY),
       ('SC@8 CoSQL', [f'e316csc_s{k}' for k in range(8)], 'e316csci', [f'e316cscy_s{k}' for k in range(8)], 'e316cscy', EMPTY)]


def load(runs, tag, route, train):
    if train: return ES.label(S.prepare('train', runs=runs, tag=tag))
    return S.prepare('dev', route, runs=runs, tag=tag)


def union(TY, TI, sync_first):
    out = []
    for ty, ti in zip(TY, TI):
        a, b = (ty, ti) if sync_first else (ti, ty)
        cands = [dict(c, slot=c['slot']) for c in a['cands']] + [dict(c, slot=c['slot'] + 8) for c in b['cands']]
        out.append(dict(ty, cands=cands, route=None))      # 并池时不用路由候选(只顶替槽 0,语义不清)
    return out


def gen_cost(runs):
    g = tot = 0
    for r in runs:
        for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); tot += 1; g += not t.get('replayed', False)
    return 100 * g / tot


def _main():
  for name, ri, ti_, ry, ty_, route in SET:
      if not all(os.path.exists(f'src/runs/{r}/traces.jsonl') for r in ri + ry): print(f'{name}:缺运行,跳过', flush=True); continue
      tr = name.startswith('train')
      TI, TY = load(ri, ti_, route, tr), load(ry, ty_, route, tr)
      assert [(t['did'], t['tid']) for t in TI] == [(t['did'], t['tid']) for t in TY]
      nr = lambda T: np.array([bool(S.select(t, prune=False, use_route=False)['ok']) for t in T])   # 三者都不用路由,口径一致
      qi, qy = nr(TI), nr(TY); mi, my = P.metr(TI, qi), P.metr(TY, qy)
      line = f'{name:<16} 不同步 {mi["QM"]:.2f}/{mi["IM"]:.2f} | 同步 {my["QM"] - mi["QM"]:+.2f}/{my["IM"] - mi["IM"]:+.2f}'
      for lab, sf in (('并池·同步优先', True), ('并池·独立优先', False)):
          TU = union(TY, TI, sf); qu = np.array([bool(S.select(t, prune=False, use_route=False)['ok']) for t in TU]); mu = P.metr(TU, qu); w = P.wl(TU, qi, qu)
          line += f' | {lab} {mu["QM"] - mi["QM"]:+.2f}/{mu["IM"] - mi["IM"]:+.2f}(对不同步 轮 {w[0]}/{w[1]} 段 {w[2]}/{w[3]})'
      line += f' | 额外生成 {gen_cost(ry):.1f}% 链-轮'
      print(line, flush=True)


if __name__ == '__main__':
    _main()
