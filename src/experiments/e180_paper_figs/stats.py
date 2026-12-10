#!/usr/bin/env python3
"""e180:论文 introduction / 方法动机用的统计(零 GPU,现役 8 链池,dev = TS 标签,train 镜像 = 原库官方口径)。
F1 按轮次:单链平均 / 最强单链 / 简化多数投票 / 部署(dev)/ oracle@8;投票捕获率 = (投票 − 单链平均)/(oracle − 单链平均)。
F2 候选数量 k = 1..8(所有 C(8,k) 子集平均):oracle@k 与 投票@k。
F3 互补:每条链的独有正解(只有它对)、去掉它后 oracle 下降。
F4 轮次间关系(gold 上一轮 → 本轮,AST 近似 SParC 的主题关系):各关系下 oracle / 投票 / 各链正确率与独有正解,看两划分是否一致。"""
import itertools, json, os, re, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error']
import anatomy as A
from blocs import load
from first_error import ts
import sqlglot
from sqlglot import exp
from mtsql.data.loader import load_dialogues

PARADIGM = {'e055首轮池': '检索示例(词面)+结构化分析', '两步规划': '先规划后写 SQL', '编辑式': '只看上一轮 SQL 做最小编辑(不展开推理)',
            'e057首轮池': '检索示例(向量)+结构化分析', 'e005': '结构化分析(不展开推理)', 'e007': '结构化分析+多重性约定(不展开推理)',
            '链式改写v2': '先改写成自足问句再写 SQL', '编辑词表': '显式编辑操作'}
OPS = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Like, exp.In, exp.Between)


def feat(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    if t is None: return None
    s = t if isinstance(t, exp.Select) else t.find(exp.Select)
    if s is None: return None
    strip = lambda x: re.sub(r'\b\w+\.', '', x.sql().lower())
    conds = set(); ccols = set()
    for w in t.find_all(exp.Where):
        for n in w.find_all(*OPS):
            if n.find(exp.Select): continue
            conds.add(strip(n)); ccols |= {c.name.lower() for c in n.find_all(exp.Column)}
    return dict(tabs=frozenset(x.name.lower() for x in t.find_all(exp.Table)),
                proj=frozenset(strip(e) for e in s.expressions),
                agg=(frozenset(type(a).__name__ for a in t.find_all(exp.AggFunc)), bool(s.args.get('group'))),
                conds=frozenset(conds), ccols=frozenset(ccols),
                order=(strip(s.args['order']) if s.args.get('order') else '', s.args['limit'].sql() if s.args.get('limit') else ''),
                setop=bool(isinstance(t, (exp.Union, exp.Except, exp.Intersect)) or len(list(t.find_all(exp.Select))) > 1))


def relation(prev, cur):
    """近似 SParC 的主题关系(Yu et al. 2019, Table 2)+ 话题切换。"""
    a, b = feat(prev), feat(cur)
    if a is None or b is None: return '无法解析'
    if not (a['tabs'] & b['tabs']): return '话题切换'
    if b['setop'] and not a['setop']: return '基于上一轮答案(嵌套/集合)'
    same_proj = a['proj'] == b['proj'] and a['agg'] == b['agg']
    same_cond = a['conds'] == b['conds']; same_order = a['order'] == b['order']
    if same_proj and a['tabs'] == b['tabs'] and not same_cond and a['ccols'] == b['ccols'] and same_order: return '换实体问同一属性(theme-property)'
    if same_proj and (not same_cond or not same_order): return '同类实体换约束(refinement)'
    if not same_proj and same_cond and same_order: return '同一实体问其他属性(theme-entity)'
    if same_proj and same_cond and same_order: return '无结构变化'
    return '多处同时变化'


def vote(names, k, SIG, FORM, OK):
    g = defaultdict(list)
    for n in names:
        if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
    if not g: return OK[(names[0], k)]
    best = max(g, key=lambda s: (len(g[s]), -min(A.NM.index(n) for n in g[s])))
    return OK[(max(g[best], key=lambda n: (FORM[(n, k)], -A.NM.index(n))), k)]


def main():
    out = {}
    for split in ('train', 'dev'):
        keys, OK, SIG, FORM = load(split)
        _, META, _, _ = A.load(split)
        depth = {k: min(k[1], 3) for k in keys}
        V = {k: vote(A.NM, k, SIG, FORM, OK) for k in keys}
        ORC = {k: any(OK[(n, k)] for n in A.NM) for k in keys}
        DEP = None
        if split == 'dev':
            R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
            by = defaultdict(dict)
            for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
            lines = [l.rstrip('\n') for l in open('src/experiments/e160_shape_values/out/pred_e160_A.sql', encoding='utf-8')]
            it = iter(lines); pred = {}
            for i in range(max(by) + 1):
                if i > 0: next(it)
                for j in sorted(by.get(i, {})): pred[(str(i), j)] = next(it)
            with ProcessPoolExecutor(max_workers=16) as ex:
                DEP = dict(zip(keys, ex.map(ts, [(pred[k], META[k]['gold'], META[k]['db']) for k in keys], chunksize=8)))
        best = max(A.NM, key=lambda n: np.mean([OK[(n, k)] for k in keys]))
        print(f'\n######## {split}({len(keys)} 轮;最强单链 = {best})')
        print('## F1 按轮次(第 1 轮 = 首轮)')
        print(f'  {"轮次":<6}{"轮数":>6}{"单链平均":>9}{"最强单链":>9}{"多数投票":>9}' + (f'{"部署":>8}' if DEP else '') + f'{"oracle@8":>10}{"投票捕获率":>11}{"oracle−投票":>12}')
        rows = []
        for d in (0, 1, 2, 3):
            ks = [k for k in keys if depth[k] == d]
            mean1 = 100 * np.mean([OK[(n, k)] for n in A.NM for k in ks]); b1 = 100 * np.mean([OK[(best, k)] for k in ks])
            v = 100 * np.mean([V[k] for k in ks]); o = 100 * np.mean([ORC[k] for k in ks])
            dp = 100 * np.mean([DEP[k] for k in ks]) if DEP else None
            cap = (v - mean1) / (o - mean1) if o > mean1 else float('nan')
            rows.append(dict(depth=d + 1, n=len(ks), mean1=mean1, best1=b1, vote=v, dep=dp, oracle=o))
            print(f'  {("第%d轮" % (d + 1)) + ("+" if d == 3 else ""):<6}{len(ks):>6}{mean1:>9.2f}{b1:>9.2f}{v:>9.2f}' + (f'{dp:>8.2f}' if DEP else '')
                  + f'{o:>10.2f}{100*cap:>10.1f}%{o-v:>12.2f}')
        print('## F2 候选数量 k(所有子集平均)')
        curve = []
        for kk in range(1, 9):
            subs = list(itertools.combinations(A.NM, kk))
            o = np.mean([np.mean([any(OK[(n, k)] for n in sb) for k in keys]) for sb in subs]) * 100
            v = np.mean([np.mean([vote(list(sb), k, SIG, FORM, OK) for k in keys]) for sb in subs]) * 100
            curve.append((kk, o, v))
        print('  ' + ' | '.join(f'k={kk}: oracle {o:.2f} / 投票 {v:.2f}' for kk, o, v in curve))
        print('## F3 互补:独有正解 / 去掉后 oracle 下降(pp)')
        for n in A.NM:
            uniq = sum(OK[(n, k)] and not any(OK[(m, k)] for m in A.NM if m != n) for k in keys)
            drop = 100 * np.mean([ORC[k] for k in keys]) - 100 * np.mean([any(OK[(m, k)] for m in A.NM if m != n) for k in keys])
            print(f'  {n:<10}{PARADIGM[n]:<28} 单链 {100*np.mean([OK[(n,k)] for k in keys]):.2f}  独有正解 {uniq:>3}  去掉后 oracle −{drop:.2f}')
        print('## F4 轮次间关系(gold 上一轮 → 本轮;追问轮)')
        rel = {}
        for k in keys:
            if k[1] == 0: continue
            rel[k] = relation(META[(k[0], k[1] - 1)]['gold'], META[k]['gold'])
        cnt = Counter(rel.values())
        rel_rows = {}
        for r_, c_ in cnt.most_common():
            ks = [k for k in rel if rel[k] == r_]
            acc = {n: 100 * np.mean([OK[(n, k)] for k in ks]) for n in A.NM}
            uniq = {n: sum(OK[(n, k)] and not any(OK[(m, k)] for m in A.NM if m != n) for k in ks) for n in A.NM}
            top = sorted(acc, key=lambda n: -acc[n])[:2]
            rel_rows[r_] = dict(n=c_, acc=acc, uniq=uniq, oracle=100 * np.mean([ORC[k] for k in ks]), vote=100 * np.mean([V[k] for k in ks]))
            print(f'  {r_:<26}{c_:>5}({100*c_/len(rel):4.1f}%)oracle {rel_rows[r_]["oracle"]:.1f} / 投票 {rel_rows[r_]["vote"]:.1f};'
                  f'最强 {top[0]} {acc[top[0]]:.1f}、{top[1]} {acc[top[1]]:.1f};独有正解最多 '
                  + ', '.join(f'{n}{u}' for n, u in sorted(uniq.items(), key=lambda x: -x[1])[:2] if u))
        out[split] = dict(F1=rows, F2=curve, F4={r: dict(n=v['n'], oracle=v['oracle'], vote=v['vote'], acc=v['acc'], uniq=v['uniq']) for r, v in rel_rows.items()})
    json.dump(out, open('src/experiments/e180_paper_figs/stats.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
