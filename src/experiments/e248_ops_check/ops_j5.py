#!/usr/bin/env python3
"""e248 用户思路 2 / 4 的 J5(train,零 GPU)。
1 分类是否合理:全 train gold 相邻两轮 AST 差分的标签分布、多标签率、条件 加/删/替换 比例、7 类主类分布。
2 规则分流器:用户问句线索规则的覆盖率、与 gold 差分的一致率(预测类 ∈ gold 可接受类)、各线索精度。
3 模型自选 OPERATION(train 镜像集四条六行程式链)与规则在同一批轮上的一致率对比;操作一致与否对单链正确率的关系。
4 继承策略的作用面:gold SCRATCH(与上一轮不共表)占比;规则判 SCRATCH 的精度 / 召回;链在 gold SCRATCH 轮上是否仍沿用上一轮表。
用法:ops_j5.py"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e248_ops_check', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
import opdiff as O

SIX = ['e216_e055fp_firstA', 'e170_shapefirst_vhfollow', 'e147_e005', 'e147_compedit']


def judge(a):
    import nodistinct as N
    from transform_probe import canon
    s, g, db = a; p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)


def pct(a, b): return f'{100 * a / max(b, 1):.1f}%'


def main():
    # 1 全 train gold
    lab = Counter(); nlab = Counter(); main7 = Counter(); combos = Counter(); n = bad = 0
    cue_n = cue_cov = cue_cons = cue_main = 0; per = defaultdict(lambda: [0, 0]); scr = [0, 0, 0]   # 规则判 SCRATCH:真 / 假;gold SCRATCH 总数
    for d in load_dialogues('sparc', 'train'):
        it = d['interaction']
        for j in range(1, len(it)):
            L = O.diff(O.comp(it[j - 1]['query']), O.comp(it[j]['query']))
            if L is None: bad += 1; continue
            n += 1; lab.update(L); nlab[min(len(L), 4)] += 1; combos[tuple(sorted(L))] += 1
            m, acc = O.op7(L); main7[m] += 1
            c = O.cue_op(it[j]['utterance'], it[j - 1]['utterance'])
            if 'SCRATCH' in L: scr[2] += 1
            if c is None: continue
            cue_cov += 1; cue_cons += c in acc; cue_main += c == m; per[c][0] += 1; per[c][1] += c in acc
            if c == 'SCRATCH': scr[0 if 'SCRATCH' in L else 1] += 1
    print(f'== 1 全 train gold 追问 {n} 轮(解析失败 {bad})')
    print('   差分标签频次:', ', '.join(f'{k} {pct(v, n)}' for k, v in lab.most_common()))
    print('   每轮标签数:', ', '.join(f'{k}{"+" if k == 4 else ""}个 {pct(v, n)}' for k, v in sorted(nlab.items())))
    print('   7 类主类:', ', '.join(f'{k} {pct(v, n)}' for k, v in main7.most_common()))
    print('   最常见组合:', '; '.join(f'{"+".join(k)} {pct(v, n)}' for k, v in combos.most_common(12)))
    print(f'== 2 规则分流:覆盖 {pct(cue_cov, n)};覆盖内与 gold 可接受类一致 {pct(cue_cons, cue_cov)},等于主类 {pct(cue_main, cue_cov)}')
    for k, (a, b) in sorted(per.items(), key=lambda x: -x[1][0]): print(f'   {k:<9} 判定 {a:>5} 轮 一致 {pct(b, a)}')
    print(f'   规则判 SCRATCH {scr[0] + scr[1]} 轮:真 SCRATCH {scr[0]}(精度 {pct(scr[0], scr[0] + scr[1])});gold SCRATCH 共 {scr[2]} 轮(占追问 {pct(scr[2], n)},召回 {pct(scr[0], scr[2])})')

    # 3 / 4 train 镜像集六行程式链
    T = {r: {(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))} for r in SIX}
    keys = sorted((k for k in T[SIX[0]] if k[1] > 0), key=lambda k: (int(k[0]), k[1]))
    jobs = [(T[r][k]['pred_sql'] or '', T[r][k]['gold'], T[r][k]['db_id']) for r in SIX for k in keys]
    with ProcessPoolExecutor(20) as ex: OK = list(ex.map(judge, jobs, chunksize=16))
    ok = {(r, k): OK[i * len(keys) + q] for i, r in enumerate(SIX) for q, k in enumerate(keys)}
    print(f'== 3 train 镜像集追问 {len(keys)} 轮:模型自选 OPERATION vs 规则(一致 = 预测类 ∈ gold 可接受类)')
    t0 = T[SIX[0]]
    for r in SIX:
        st = Counter()
        for k in keys:
            t = T[r][k]; pk = (k[0], k[1] - 1)
            L = O.diff(O.comp(t0[pk]['gold']), O.comp(t['gold']))
            if L is None: continue
            m, acc = O.op7(L); mo = O.model_op(t.get('response')); c = O.cue_op(t['question'], t0[pk]['question'])
            st['n'] += 1; st['有OP'] += mo is not None; st['模型一致'] += mo in acc
            st['规则覆盖'] += c is not None; st['规则一致'] += c in acc
            if c is not None: st['覆盖内模型一致'] += mo in acc
            st['模型等主类'] += mo == m
            g = 'op对' if mo in acc else 'op错'; st[g] += 1; st[g + '_SQL对'] += ok[(r, k)]
            # 4 继承:gold SCRATCH 轮上链是否沿用上一轮(与本链上一轮 SQL 共表)
            if 'SCRATCH' in L:
                own = O.diff(O.comp(T[r][pk]['pred_sql']), O.comp(t['pred_sql']))
                st['gS'] += 1; st['gS_链也重起'] += own is not None and 'SCRATCH' in own; st['gS_SQL对'] += ok[(r, k)]
                st['gS_模型标SCRATCH'] += mo == 'SCRATCH'
        print(f'   {r:<26} 有 OP {pct(st["有OP"], st["n"])}  模型一致 {pct(st["模型一致"], st["n"])}(等主类 {pct(st["模型等主类"], st["n"])})'
              f'  | 规则覆盖 {pct(st["规则覆盖"], st["n"])} 覆盖内:规则一致 {pct(st["规则一致"], st["规则覆盖"])} vs 模型一致 {pct(st["覆盖内模型一致"], st["规则覆盖"])}')
        print(f'      op 一致时 SQL 对 {pct(st["op对_SQL对"], st["op对"])}({st["op对"]} 轮)/ op 不一致时 {pct(st["op错_SQL对"], st["op错"])}({st["op错"]} 轮)'
              f'  | gold SCRATCH {st["gS"]} 轮:链也重起 {pct(st["gS_链也重起"], st["gS"])}、模型标 SCRATCH {pct(st["gS_模型标SCRATCH"], st["gS"])}、SQL 对 {pct(st["gS_SQL对"], st["gS"])}')


if __name__ == '__main__':
    main()
