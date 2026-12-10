#!/usr/bin/env python3
"""e171 J5:追问轮"形状继承决定"错误的覆盖面(train 镜像,零 GPU)。
对每个追问轮,四个形状维度上各有一个"继承决定"= 本轮与上一轮是否相同:
  列(投影集合,去别名)/ 分组(GROUP BY 有无与键)/ 排序条数(ORDER BY 方向 + LIMIT)/ 形式(计数 / 其他聚合单值 / 列表)。
gold 的决定 = gold 本轮 vs gold 上一轮;模型的决定 = 模型本轮 vs 模型自己上一轮(预测历史)。
继承错 = 某维度两者决定不同。统计:答错的追问轮中有继承错的比例(按维度),以及答对轮中的比例(基线)。
对象:e057 + 形状链(e160_shape)与部署式最终答案(简化数票 + H1b)。"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e147_train_mirror', 'src/experiments/e158_calibration_hints', 'src/experiments/e163_first_error']
import anatomy as A
from blocs import load
from repair_mirror import rep
from transform_probe import canon, run
from h1_rule import rewrite as h1b
import sqlglot
from sqlglot import exp
from mtsql.data.loader import load_dialogues


def shape(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    if t is None: return None
    s = t if isinstance(t, exp.Select) else t.find(exp.Select)
    if s is None: return None
    cols = frozenset(re.sub(r'\bt\d+\.|\b\w+\.', '', (e.unalias() if isinstance(e, exp.Alias) else e).sql().lower()) for e in s.expressions)
    aggs = [e for e in s.expressions if e.find(exp.AggFunc)]
    form = 'count' if len(s.expressions) == 1 and s.expressions[0].find(exp.Count) and not s.args.get('group') else \
           ('value' if aggs and len(aggs) == len(s.expressions) and not s.args.get('group') else 'list')
    grp = frozenset(re.sub(r'\b\w+\.', '', g.sql().lower()) for g in s.args['group'].expressions) if s.args.get('group') else frozenset()
    order = (tuple(bool(o.args.get('desc')) for o in s.args['order'].expressions) if s.args.get('order') else None,
             s.args['limit'].sql() if s.args.get('limit') else None)
    return dict(列=cols, 分组=grp, 排序条数=order, 形式=form)


def main():
    keys, META, SQL, _ = A.load('train')
    _, OK0, SIG, FORM = load('train')
    mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json')); D = load_dialogues('sparc', 'train')
    Q = {k: D[mids[int(k[0])]]['interaction'][k[1]]['utterance'] for k in keys}
    d = {}
    for l in open('src/runs/e160_shape/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); d[(str(t['dialog_id']), int(t['turn_id']))] = t
    with ProcessPoolExecutor(max_workers=16) as ex:
        CH = dict(ex.map(rep, [(k, (d[k]['pred_sql'] or '').strip(), META[k]['db']) for k in keys], chunksize=32))
    FIN = {}
    for k in keys:
        g = defaultdict(list)
        for n in A.NM:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        if not g: FIN[k] = SQL[(A.NM[0], k)]; continue
        best = max(g, key=lambda s: (len(g[s]), -min(A.NM.index(n) for n in g[s])))
        r = max(g[best], key=lambda n: (FORM[(n, k)], -A.NM.index(n)))
        FIN[k] = h1b(SQL[(r, k)], Q[k], True) or SQL[(r, k)]
    jobs = sorted({(s, META[k]['db']) for k in keys for s in (CH[k], FIN[k], META[k]['gold'])})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    def ok(s, k):
        g = RAW[(META[k]['gold'], META[k]['db'])]; r = RAW.get((s, META[k]['db']))
        if r is None or g is None or canon(r) != canon(g): return False
        return canon(r, True) == canon(g, True) if 'order by' in META[k]['gold'].lower() else True
    gold = {k: META[k]['gold'] for k in keys}
    for name, P in (('e057+形状 链', CH), ('部署式最终答案', FIN)):
        C = {True: Counter(), False: Counter()}; N = Counter(); gold_keep = Counter(); pred_keep = Counter()
        for k in keys:
            if k[1] == 0: continue
            p = (k[0], k[1] - 1)
            gs, gp, ps, pp = shape(gold[k]), shape(gold[p]), shape(P[k]), shape(P[p])
            if None in (gs, gp, ps, pp): continue
            o = ok(P[k], k); N[o] += 1
            bad = [dim for dim in gs if (gs[dim] == gp[dim]) != (ps[dim] == pp[dim])]
            for dim in bad: C[o][dim] += 1
            C[o]['任一维度'] += bool(bad)
            for dim in gs: gold_keep[dim] += gs[dim] == gp[dim]; pred_keep[dim] += ps[dim] == pp[dim]
        n = N[True] + N[False]
        print(f'\n## {name}:追问轮 {n}(对 {N[True]} / 错 {N[False]})')
        for dim in ('列', '分组', '排序条数', '形式', '任一维度'):
            print(f'  {dim:<8} 继承决定与 gold 不同:错轮 {C[False][dim]:>4}({100*C[False][dim]/N[False]:4.1f}%)  对轮 {C[True][dim]:>4}({100*C[True][dim]/N[True]:4.1f}%)'
                  + (f'   保留率 gold {100*gold_keep[dim]/n:.0f}% / 模型 {100*pred_keep[dim]/n:.0f}%' if dim != '任一维度' else ''))


if __name__ == '__main__':
    main()
