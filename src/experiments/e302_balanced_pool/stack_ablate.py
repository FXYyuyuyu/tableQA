#!/usr/bin/env python3
"""e302 部署栈组件拆解(诊断,不用于选配置):现役池 vs P1 同步池,复刻栈逐组件的 QM(dev 官方 / train 自造测试库)。
组件:多数票(R1/R2/R4 修复后候选)→ + 剪枝规则 → + 空结果回退 → 簇内代表(slot / form 先验)→ + 路由通道(仅 dev)。"""
import os, sys
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e286_em_select'), os.path.join(REPO, 'src/experiments/e289_new_chains'),
                os.path.join(REPO, 'src/experiments/e302_balanced_pool')]
VAR = [('多数票(簇内取最小槽)', dict(prune=False, fb=False, rep_mode='slot', use_route=False)),
       ('+ 剪枝规则', dict(prune=True, fb=False, rep_mode='slot', use_route=False)),
       ('+ 空结果回退', dict(prune=True, fb=True, rep_mode='slot', use_route=False)),
       ('+ 簇内写法先验(form)', dict(prune=True, fb=True, rep_mode='form', use_route=False)),
       ('+ 路由通道(完整栈)', dict(prune=True, fb=True, rep_mode='form', use_route=True))]


def main():
    import sel as S
    import eval_slot as ES
    import evaluate as EV
    P1d = ['e302s_e215d_e055fp_lessonfirst', 'e302s_e139_plan2', 'e302s_e142_chainrw_bankv2', 'e302s_e179d_opfirst_a7', 'e302s_e139_e005',
           'e302s_e302d_plan2_nt', 'e302s_e302d_chainrw_nt', 'e302s_e302d_a7_nt']
    pools = [('dev 现役', S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl')),
             ('dev P1', S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl', runs=P1d, tag='e302s')),
             ('train 现役', ES.label(S.prepare('train'))),
             ('train P1', ES.label(S.prepare('train', runs=['e302s_' + r for r in EV.P1], tag='e302s')))]
    for nm, T in pools:
        line = f'{nm:<10}'
        for vn, kw in VAR:
            if nm.startswith('train') and kw['use_route']: continue
            line += f' | {vn} {100*np.mean([S.select(t, **kw)["ok"] for t in T]):.2f}'
        print(line, flush=True)


if __name__ == '__main__':
    main()
