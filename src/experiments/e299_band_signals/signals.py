#!/usr/bin/env python3
"""e299 选择端可达空间:所有有分歧的轮(≥2 个执行簇),胜出簇 W vs 次大簇 R。对一组尚未用作改选依据的可观测信号,
"信号偏向 R 时改选 R"的 改对 / 改错(全部轮;另报只错一轮对话内的轮)。train 自造测试库口径,dev 官方。
信号:
  L  推理长度(按链 z 分数;簇均值):R 更短(推理更顺)
  K  执行核对(e289 修正版)开火:W 开火而 R 不开火
  D  簇内写法分歧:R 的成员 SQL 文本更一致(不同写法数 / 成员数 更小)
  M  程式多样性:R 的支持者覆盖的程式种类(六行程式 / plan2 / edit / chainrw / A7)比 W 多
  N  不展开推理链支持:R 含 no-think 链而 W 不含
  V  票差:W − R ≤ 1(对照)"""
import json, os, re, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e286_em_select'), os.path.join(REPO, 'src/experiments/e292_exec_veto')]
PROG = {'train': ['six', 'plan2', 'edit', 'six', 'six', 'a7', 'chainrw', 'six'], 'dev': ['six', 'plan2', 'edit', 'six', 'six', 'a7', 'chainrw', 'six']}
NOTHINK = {2, 4}                                     # e139_edit / e139_e005(train 同构)


def think_len(r):
    r = r or ''
    return len(r.split('</think>')[0]) if '</think>' in r else len(r)


def main():
    import em_class as EC
    import j5 as V
    for sp in ('train', 'dev'):
        S, T = EC.load(sp)
        runs = [('e247t5_' if sp == 'train' else 'e241_') + c for c in S.CH[sp]]
        RESP = [{(str(t['dialog_id']), t['turn_id']): think_len(t.get('response')) for t in map(json.loads, open(f'{REPO}/src/runs/{r}/traces.jsonl'))} for r in runs]
        z = []
        for i in range(8):
            v = np.array(list(RESP[i].values()), float); z.append((v.mean(), v.std() + 1e-9))
        rows = []
        for t in T:
            info = {}; ch = S.select(t, info=info)
            g = info.get('groups', {})
            if len(g) < 2 or 'win' not in info: continue
            cands = [dict(c) for c in t['cands']]
            if t.get('route') and t['route']['sql']: cands[0] = dict(t['route'], slot=0)
            w = info['win']; others = sorted([k for k in g if k != w], key=lambda k: (-len(g[k]), min(cands[j]['slot'] for j in g[k])))
            r = others[0]
            def feat(k):
                mem = [cands[j] for j in g[k]]
                L = np.mean([(RESP[m['slot']].get((t['did'], t['tid']), 0) - z[m['slot']][0]) / z[m['slot']][1] for m in mem])
                return dict(n=len(mem), L=L, D=len({m['sql'] for m in mem}) / len(mem), M=len({PROG[sp][m['slot']] for m in mem}),
                            N=any(m['slot'] in NOTHINK for m in mem), rep=S.stage2(mem, t['db'])['sql'], ok=any(m['ok'] for m in mem))
            fw, fr = feat(w), feat(r)
            rows.append(dict(t=t, W=fw, R=fr, wok=ch['ok'], rok=fr['ok']))
        jobs = sorted({(x[k]['rep'], x['t']['q'], x['t']['db']) for x in rows for k in ('W', 'R')})
        with ProcessPoolExecutor(20) as ex: F = dict(ex.map(V.flags, jobs, chunksize=8))
        # 只错一轮的对话(按复刻提交)
        D = defaultdict(list)
        for t in T: D[t['did']].append(S.select(t)['ok'])
        single = {d for d, v in D.items() if sum(not x for x in v) == 1}
        conds = {'L R 推理更短(z 差 ≥0.5)': lambda x: x['R']['L'] < x['W']['L'] - 0.5,
                 'K W 核对开火而 R 不开火': lambda x: bool(F[(x['W']['rep'], x['t']['q'], x['t']['db'])]) and not F[(x['R']['rep'], x['t']['q'], x['t']['db'])],
                 'D R 簇内写法更一致': lambda x: x['R']['D'] < x['W']['D'] and x['R']['n'] >= 2,
                 'M R 程式种类更多': lambda x: x['R']['M'] > x['W']['M'],
                 'N R 含不展开推理链、W 不含': lambda x: x['R']['N'] and not x['W']['N'],
                 'V 票差 ≤1': lambda x: x['W']['n'] - x['R']['n'] <= 1,
                 'D∧V 写法更一致且票差 ≤1': lambda x: x['R']['D'] < x['W']['D'] and x['R']['n'] >= 2 and x['W']['n'] - x['R']['n'] <= 1,
                 'D∧V2 写法更一致且票差 ≤2': lambda x: x['R']['D'] < x['W']['D'] and x['R']['n'] >= 2 and x['W']['n'] - x['R']['n'] <= 2,
                 'D1 R 成员写法完全相同、W 不同': lambda x: x['R']['D'] * x['R']['n'] == 1 and x['R']['n'] >= 2 and x['W']['D'] * x['W']['n'] > 1,
                 'D1∧V R 写法完全相同、W 不同、票差 ≤1': lambda x: x['R']['D'] * x['R']['n'] == 1 and x['R']['n'] >= 2 and x['W']['D'] * x['W']['n'] > 1 and x['W']['n'] - x['R']['n'] <= 1,
                 'M∧V 程式更多且票差 ≤1': lambda x: x['R']['M'] > x['W']['M'] and x['W']['n'] - x['R']['n'] <= 1}
        n_r = sum(x['rok'] and not x['wok'] for x in rows); n_w = sum(x['wok'] and not x['rok'] for x in rows)
        print(f'== {sp}:有分歧 {len(rows)} 轮;次大簇对而胜出错 {n_r},胜出对而次大簇错 {n_w}(盈亏线 {100*n_w/(n_r+n_w):.1f}%)')
        for nm, f in conds.items():
            sel = [x for x in rows if f(x)]; gw = sum(x['rok'] and not x['wok'] for x in sel); gl = sum(x['wok'] and not x['rok'] for x in sel)
            s1 = [x for x in sel if x['t']['did'] in single]
            print(f'   {nm}:开火 {len(sel)},改对/改错 {gw}/{gl}' + (f'(精度 {100*gw/(gw+gl):.1f}%)' if gw + gl else '') +
                  f';只错一轮对话内 {sum(x["rok"] and not x["wok"] for x in s1)}/{sum(x["wok"] and not x["rok"] for x in s1)}')


if __name__ == '__main__':
    main()
