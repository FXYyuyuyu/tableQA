#!/usr/bin/env python3
"""e316 链内附加物逐项归因(零 GPU,复刻栈不剪枝无路由,不同步池):在 train 镜像 / SParC dev(重建)/ CoSQL 上,把冻结池第 k 槽换成同槽纯范式运行
(只去掉该槽附加物,其余不变),报 ΔQM / ΔIM 与轮 / 整段赢输。三处同号为正才算"贡献清晰"。
槽 0 首轮经验;槽 3 答案形状 + 取值提示 + 链内形状修正(train 无形状修正);槽 5 A7 门控 + 链内形状修正(dev 另有"只去门控"e313d_p5)。"""
import os, sys
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path.insert(0, os.path.join(REPO, 'src/experiments/e316_paper_runs'))
import p0_core as P
S, ES = P.S, P.ES
EMPTY = 'src/experiments/e316_paper_runs/empty_route.jsonl'
D8 = P.runs('dev', False); RB = ['e316r_' + x for x in D8[:7]] + ['e312d_p7']
SET = {'train 镜像': (list(S.CH['train']), 'e316n', {0: 'e312t_p0', 3: 'e312t_p3', 5: 'e312t_p5'}, True),
       'SParC dev 重建': (RB, 'e316dc_all_nr', {0: 'e312d_p0', 3: 'e312d_p3', 5: 'e312d_p5', 55: 'e313d_p5'}, False),
       'CoSQL': (['e316c_' + x for x in ['e055fp_lesson', 'plan2', 'edit', 'e170fix', 'e005', 'a7', 'chainrw', 'compedit']], 'e316cns',
                 {0: 'e316c_p0', 3: 'e316c_p3', 5: 'e316c_p5'}, False)}
NAME = {0: '去首轮经验', 3: '去形状+取值提示(+形状修正)', 5: '去 A7 门控+形状修正', 55: '只去 A7 门控'}
nr = lambda T: P.np.array([bool(S.select(t, prune=False, use_route=False)['ok']) for t in T])
for lab, (runs, tag, sw, tr) in SET.items():
    load = (lambda rr, tg: ES.label(S.prepare('train', runs=rr, tag=tg))) if tr else (lambda rr, tg: S.prepare('dev', EMPTY, runs=rr, tag=tg))
    T0 = load(runs, tag); q0 = nr(T0); m0 = P.metr(T0, q0)
    print(f'== {lab}:冻结池(不同步)QM {m0["QM"]:.2f} IM {m0["IM"]:.2f}', flush=True)
    for k, r in sw.items():
        if not os.path.exists(f'src/runs/{r}/traces.jsonl'): print(f'   {NAME[k]}:缺 {r}', flush=True); continue
        rr = list(runs); rr[k % 50] = r; T = load(rr, f'e316aa_{lab[:5]}_{k}'); q = nr(T); m = P.metr(T, q); w = P.wl(T, q0, q)
        print(f'   {NAME[k]:<20} ΔQM {m["QM"] - m0["QM"]:+.2f} ΔIM {m["IM"] - m0["IM"]:+.2f}(轮 {w[0]}/{w[1]},整段 {w[2]}/{w[3]})'
              f' ⇒ 附加物贡献 {m0["QM"] - m["QM"]:+.2f}/{m0["IM"] - m["IM"]:+.2f}', flush=True)
