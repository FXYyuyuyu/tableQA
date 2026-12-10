#!/usr/bin/env python3
"""e163:失败对话的首个错误轮扎堆在哪(零 GPU)。

对每段失败对话取**首个错误轮**,按两个维度交叉统计:
  改动类型(由 gold 决定,只作分析):该轮 gold 相对上一轮 gold 的结构变化——
      首轮 / 只改条件(同表同投影)/ 只改投影 / 聚合变化(分组或聚合函数)/ 排序或条数 / 换表(用表集合不是超集)/
      加集合运算或嵌套 / 多处变化 / 无结构变化(取值等)
  票差区间:胜出(错)簇票数 − 答对的链数;平票(0)/ 1 / 2–3 / ≥4 / 池内无正解。
dev:对象 = 现役最优(e142 栈 + H1b)逐轮提交(官方 TS 判对);簇与票 = 现役 8 条链(chan_eval,TS 标签)。
train 镜像:简化数票(最大簇 → 写法先验)+ 原库官方口径判对。看两个划分上扎堆位置是否一致。
另报:该首错轮若被救回,整段对话是否就对了(= 首错轮之后没有别的错)。
"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy']
import anatomy as A
from transform_probe import canon, run
import sqlglot
from sqlglot import exp
from mtsql.data.loader import load_dialogues


def parts(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    if t is None: return None
    s = t if isinstance(t, exp.Select) else t.find(exp.Select)
    tabs = frozenset(x.name.lower() for x in t.find_all(exp.Table))
    proj = frozenset(re.sub(r'\bt\d+\.', '', e.sql().lower()) for e in s.expressions) if s is not None else frozenset()
    conds = frozenset()
    if s is not None and s.args.get('where') is not None:
        conds = frozenset(re.sub(r'\bt\d+\.', '', c.sql().lower()) for c in s.args['where'].find_all(exp.Condition)
                          if isinstance(c, (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Like, exp.In)))
    aggs = frozenset(type(a).__name__ for a in t.find_all(exp.AggFunc))
    grp = bool(s is not None and s.args.get('group'))
    order = (bool(s is not None and s.args.get('order')), s.args['limit'].sql() if s is not None and s.args.get('limit') else '')
    setop = bool(t.find(exp.Union) or t.find(exp.Intersect) or t.find(exp.Except)) or len(list(t.find_all(exp.Select))) > 1
    return dict(tabs=tabs, proj=proj, conds=conds, aggs=aggs, grp=grp, order=order, setop=setop)


def change_type(prev_gold, gold):
    if prev_gold is None: return '首轮'
    a, b = parts(prev_gold), parts(gold)
    if a is None or b is None: return '无法解析'
    ch = []
    if not (b['tabs'] >= a['tabs'] or b['tabs'] <= a['tabs']) or (b['tabs'] != a['tabs'] and not (a['tabs'] & b['tabs'])): ch.append('换表')
    elif b['tabs'] > a['tabs']: ch.append('加表')
    elif b['tabs'] < a['tabs']: ch.append('减表')
    if b['setop'] and not a['setop']: ch.append('加集合/嵌套')
    if (a['aggs'], a['grp']) != (b['aggs'], b['grp']): ch.append('聚合变化')
    if a['order'] != b['order']: ch.append('排序/条数')
    if a['proj'] != b['proj'] and '聚合变化' not in ch: ch.append('只改投影')
    if a['conds'] != b['conds']: ch.append('改条件')
    if not ch: return '无结构变化'
    return ch[0] if len(ch) == 1 else '多处变化'


def ts(a):
    from t2sql.genutil import ex_correct
    s, g, db = a
    try: return bool(ex_correct(s, g, db))
    except Exception: return False


def band(win_votes, right_votes):
    if right_votes == 0: return '池内无正解'
    d = win_votes - right_votes
    return '数票已对' if d < 0 else ('平票' if d == 0 else ('票差1' if d == 1 else ('票差2-3' if d <= 3 else '票差≥4')))


def analyse(name, keys, META, SQL, OKc, OKdep, golds_by_dialog):
    """OKc[(n,k)] 链判对;OKdep[k] 部署判对;golds_by_dialog[did][turn] = gold。"""
    jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in A.NM for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: CAN = {a: canon(r) for a, r in ex.map(run, jobs, chunksize=64)}
    D = defaultdict(list)
    for k in keys: D[k[0]].append(k)
    rows = []
    for did, ks in D.items():
        ks = sorted(ks, key=lambda k: k[1])
        bad = [k for k in ks if not OKdep[k]]
        if not bad: continue
        k = bad[0]
        g = Counter(CAN.get((SQL[(n, k)], META[k]['db'])) for n in A.NM if CAN.get((SQL[(n, k)], META[k]['db'])) is not None)
        win = g.most_common(1)[0][1] if g else 0
        right = sum(OKc[(n, k)] for n in A.NM)
        pg = golds_by_dialog[did].get(k[1] - 1) if k[1] > 0 else None
        rows.append(dict(ct=change_type(pg, META[k]['gold']), band=band(win, right), only=len(bad) == 1, depth=min(k[1], 3)))
    n_fail = len(rows); n_dlg = len(D)
    print(f'\n######## {name}:{n_dlg} 段对话,失败 {n_fail} 段;首错轮所在深度 ' +
          ' / '.join(f'轮{d} {v}' for d, v in sorted(Counter(r["depth"] for r in rows).items())))
    bands = ['数票已对', '平票', '票差1', '票差2-3', '票差≥4', '池内无正解']
    cts = [c for c, _ in Counter(r['ct'] for r in rows).most_common()]
    print(f'  {"改动类型":<12}{"段数":>5}' + ''.join(f'{b:>10}' for b in bands) + f'{"救回即整段对":>12}')
    for c in cts:
        rs = [r for r in rows if r['ct'] == c]
        print(f'  {c:<12}{len(rs):>5}' + ''.join(f'{sum(r["band"]==b for r in rs):>10}' for b in bands) + f'{sum(r["only"] for r in rs):>12}')
    print(f'  {"合计":<12}{n_fail:>5}' + ''.join(f'{sum(r["band"]==b for r in rows):>10}' for b in bands) + f'{sum(r["only"] for r in rows):>12}')
    return rows


def main():
    # ---- dev:现役最优(e142 栈 + H1b)
    keys, META, SQL, TSL = A.load('dev')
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
    print(f'dev 部署(现役 + H1b)逐轮 TS {100*sum(DEP.values())/len(keys):.2f}')
    Dv = load_dialogues('sparc', 'dev')
    gd = {str(i): {j: t['query'] for j, t in enumerate(d['interaction'])} for i, d in enumerate(Dv)}
    analyse('dev(现役部署)', keys, META, SQL, TSL, DEP, gd)
    # ---- train 镜像:简化数票
    keys, META, SQL, _ = A.load('train')
    jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in A.NM for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    CAN = {a: canon(r) for a, r in RAW.items()}
    def ok(s, k):
        g = (META[k]['gold'], META[k]['db']); c = CAN.get((s, META[k]['db']))
        if c is None or c != CAN[g]: return False
        return canon(RAW[(s, META[k]['db'])], True) == canon(RAW[g], True) if 'order by' in META[k]['gold'].lower() else True
    OKc = {(n, k): ok(SQL[(n, k)], k) for n in A.NM for k in keys}
    DEPt = {}
    for k in keys:
        g = defaultdict(list)
        for n in A.NM:
            c = CAN.get((SQL[(n, k)], META[k]['db']))
            if c is not None: g[c].append(n)
        if not g: DEPt[k] = False; continue
        best = max(g, key=lambda c: (len(g[c]), -min(A.NM.index(n) for n in g[c])))
        r = max(g[best], key=lambda n: (float(A.E.SIGN @ A.E.form(SQL[(n, k)])), -A.NM.index(n)))
        DEPt[k] = OKc[(r, k)]
    print(f'\ntrain 镜像 简化数票 {100*sum(DEPt.values())/len(keys):.2f}')
    mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json'))
    Dt = load_dialogues('sparc', 'train')
    gt = {str(p): {j: t['query'] for j, t in enumerate(Dt[mids[p]]['interaction'])} for p in range(len(mids))}
    analyse('train 镜像(简化数票)', keys, META, SQL, OKc, DEPt, gt)


if __name__ == '__main__':
    main()
