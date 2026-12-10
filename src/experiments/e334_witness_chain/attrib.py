#!/usr/bin/env python3
"""e334 步骤 1(零 GPU,CoSQL train 镜像，复刻栈 + U/IX/NOJ2):用户 10-31 要求的错误归因。
对 plain(e327t_plain)错例、池胜者错例，按"预测 vs gold"的 AST 差异归类(多标签 + 主类):
  继承(漏继承 gold 与上一轮 gold 共有的条件 / 过继承上一轮条件而 gold 不要)、关系(表集合或连接路径)、值(同列不同字面值)、
  聚合(聚合函数 / GROUP BY / HAVING)、集合(UNION/INTERSECT/EXCEPT)、排序(ORDER/LIMIT)、条件(其他 WHERE 差异)、粒度(投影列 / DISTINCT)。
主类优先级：继承 > 关系 > 值 > 聚合 > 集合 > 排序 > 条件 > 粒度。并按 plain 错时 是否与胜者同错 拆开;另报各链(现役 8 + e327 三条)错时同胜者率。"""
import os, sys
from collections import Counter, defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
os.environ.update(UNCAST='1', UGROUND='1', IXPREF='1', NOJ2='1')
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e278_train_testsuite', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
from slot_swap import BASE, labeled
import sqlglot
from sqlglot import exp

CMP = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Like, exp.In, exp.Between, exp.Is)


def feats(sql):
    try: r = sqlglot.parse_one(sql.replace('! =', '!=').replace('> =', '>=').replace('< =', '<='), read='sqlite')
    except Exception: return None
    f = dict(tab=set(), pred=set(), predc=set(), agg=Counter(), grp=set(), proj=[], dist=False, order=set(), limit=False, setop=set(), having=False, nsub=0)
    f['tab'] = {t.name.lower() for t in r.find_all(exp.Table)}
    for p in r.find_all(*CMP):
        if isinstance(p.parent, CMP): continue
        cols = sorted(c.name.lower() for c in p.find_all(exp.Column)); lits = sorted(str(l.this).lower().strip() for l in p.find_all(exp.Literal))
        f['pred'].add((type(p).__name__, tuple(cols), tuple(lits))); f['predc'].add((tuple(cols), type(p).__name__))
    for a in r.find_all(exp.AggFunc): f['agg'][(type(a).__name__, tuple(sorted(c.name.lower() for c in a.find_all(exp.Column))))] += 1
    for g in r.find_all(exp.Group): f['grp'] |= {c.name.lower() for c in g.find_all(exp.Column)}
    f['having'] = r.find(exp.Having) is not None
    sel = r if isinstance(r, exp.Select) else r.find(exp.Select)
    if sel is not None:
        f['proj'] = sorted((type(e.unalias()).__name__, tuple(sorted(c.name.lower() for c in e.find_all(exp.Column)))) for e in sel.expressions)
        f['dist'] = bool(sel.args.get('distinct'))
    for o in r.find_all(exp.Ordered): f['order'].add((tuple(sorted(c.name.lower() for c in o.find_all(exp.Column))), bool(o.args.get('desc'))))
    f['limit'] = r.find(exp.Limit) is not None
    f['setop'] = {type(s).__name__ for s in r.find_all(exp.Union, exp.Intersect, exp.Except)}
    return f


def kinds(pred, gold, pgold, ppred):
    a, b = feats(pred), feats(gold)
    if a is None or b is None: return ['解析失败']
    pg = feats(pgold) if pgold else None; pp = feats(ppred) if ppred else None
    K = []
    miss = (b['pred'] - a['pred']); extra = (a['pred'] - b['pred'])
    inh = False
    if pg is not None:
        if miss & pg['pred']: inh = True                                   # 漏继承
        prev = pg['pred'] | (pp['pred'] if pp else set())
        if extra & prev: inh = True                                       # 过继承
    if inh: K.append('继承')
    if a['tab'] != b['tab']: K.append('关系')
    # 值：同列同算子，字面值不同
    mc = {(c, o) for o, c, l in miss}; ec = {(c, o) for o, c, l in extra}
    if mc & ec: K.append('值')
    if a['agg'] != b['agg'] or a['grp'] != b['grp'] or a['having'] != b['having']: K.append('聚合')
    if a['setop'] != b['setop']: K.append('集合')
    if a['order'] != b['order'] or a['limit'] != b['limit']: K.append('排序')
    if (miss or extra) and not (mc & ec) and not inh: K.append('条件')
    if a['proj'] != b['proj'] or a['dist'] != b['dist']: K.append('粒度')
    return K or ['无结构差异']


PRI = ['继承', '关系', '值', '聚合', '集合', '排序', '条件', '粒度', '无结构差异', '解析失败']
sig = lambda c, db: (S.exq(c['sql'], db) or {}).get('sig') if c['sql'] else None

if __name__ == '__main__':
    runs0, tag0 = BASE['cosql']; A = labeled('cosql', runs0, tag0)
    W = [S.select(t, prune=False, use_route=False) for t in A]
    by = defaultdict(dict)
    for i, t in enumerate(A): by[t['did']][t['tid']] = i
    prevg = {}; prevp = {}
    for d, v in by.items():
        ks = sorted(v)
        for j, k in enumerate(ks):
            i = v[k]; prevg[i] = A[v[ks[j - 1]]]['gold'] if j else None; prevp[i] = W[v[ks[j - 1]]]['sql'] if j else None
    first = set()
    for d, v in by.items():
        for k in sorted(v):
            if not W[v[k]]['ok']: first.add(v[k]); break
    X = [t['cands'][0] for t in labeled('cosql', ['e327t_plain'] * 8, 'e327_e327t_plain')]
    groups = {'池胜者错(全部)': [], '池胜者错·首错轮': [], 'plain 错·同胜者': [], 'plain 错·不同胜者': [], 'plain 对·池错(独有价值)': []}
    for i, t in enumerate(A):
        w = W[i]; x = X[i]
        if not w['ok']:
            groups['池胜者错(全部)'].append((i, w['sql']))
            if i in first: groups['池胜者错·首错轮'].append((i, w['sql']))
            if x['ok']: groups['plain 对·池错(独有价值)'].append((i, w['sql']))
        if not x['ok'] and x['sql']:
            same = sig(x, t['db']) is not None and sig(x, t['db']) == sig(w, t['db'])
            groups['plain 错·同胜者' if same else 'plain 错·不同胜者'].append((i, x['sql']))
    for g, L in groups.items():
        M = Counter(); P = Counter(); fu = Counter()
        for i, s in L:
            ks = kinds(s, A[i]['gold'], prevg[i], prevp[i]); M.update(ks); p = min(ks, key=PRI.index); P[p] += 1
            fu['首轮' if prevg[i] is None else '追问'] += 1
        n = len(L)
        print(f'== {g}:{n} 轮({dict(fu)})')
        print('   主类 ' + ' '.join(f'{k} {P[k]}({100*P[k]/n:.0f}%)' for k in PRI if P[k]))
        print('   多标签 ' + ' '.join(f'{k} {M[k]}({100*M[k]/n:.0f}%)' for k in PRI if M[k]), flush=True)
    # 各链错时同胜者率(按链的推理形态分组看"流程相同"是否是同错来源)
    print('== 各链 错时同胜者率 / 单链')
    C = {f'槽{k} {r[14:]}': [t['cands'][k] for t in A] for k, r in enumerate(runs0)}
    for rn in ('e327t_anchor', 'e327t_reldrv', 'e327t_plain'): C[rn] = [t['cands'][0] for t in labeled('cosql', [rn] * 8, 'e327_' + rn)]
    for n, cs in C.items():
        e = [i for i, c in enumerate(cs) if not c['ok']]
        sm = sum(1 for i in e if cs[i]['sql'] and sig(cs[i], A[i]['db']) == sig(W[i], A[i]['db']))
        print(f'   {n:20s} 单链 {100*(len(cs)-len(e))/len(cs):5.1f} 错时同胜者 {100*sm/len(e):.0f}%')
