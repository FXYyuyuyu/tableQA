#!/usr/bin/env python3
"""e247 第 6 点(形状修正覆盖面),只在 train 镜像集设计(J8)。
池答案 = 原 8 链简化多数票 + H1b(与部署栈同序),判对 = 官方语义(删 DISTINCT,原库)。
1 基率:答错轮中"只差投影"的占比——多列(预测列含 gold 全部列,多出列)/ 少列 / 其余;多列轮里多出的列是什么角色
  (排序键 / 等值过滤列 / 分组键 / 聚合 / 主键 / 其他)。
2 候选删列规则(AST,单向):触发 / 修好 / 改坏,盈亏线 = 修好占 >50%(改写不经投票,对错直接相抵)。
用法:shape_scan.py [train|dev](dev 只在规则定下后跑一次)"""
import itertools, json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy',
                'src/experiments/e158_calibration_hints']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sqlglot
from sqlglot import exp
import sync_run as SR
import nodistinct as N
from transform_probe import canon
from h1_rule import rewrite as h1b

SPLIT = sys.argv[1] if len(sys.argv) > 1 else 'train'
POOL = {'train': ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit'],
        'dev': ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']}[SPLIT]
TAG = os.environ.get('TAG', '')


def rows(a):
    s, db = a; return N.job((s or '', db))[1]


def toks(s): return set(re.findall(r'[a-z]+', (s or '').lower().replace('_', ' ')))


def stem(w): return w[:-1] if w.endswith('s') and len(w) > 3 else w


def mentioned(col, q):
    """列名的词(去复数)是否出现在问句中。"""
    qt = {stem(w) for w in toks(q)}
    ct = {stem(w) for w in toks(col)} - {'id', 'name', 'the'}
    return bool(ct) and ct <= qt


def sel(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    return t if isinstance(t, exp.Select) else None


def eq_filter_cols(s):
    w = s.args.get('where')
    if not w: return set()
    out = set(); stack = [w.this]
    while stack:
        n = stack.pop()
        if isinstance(n, exp.And): stack += [n.left, n.right]
        elif isinstance(n, exp.Paren): stack.append(n.this)
        elif isinstance(n, exp.EQ) and isinstance(n.left, exp.Column) and isinstance(n.right, exp.Literal): out.add(n.left.name.lower())
    return out


def role(s, e):
    inner = e.this if isinstance(e, exp.Alias) else e
    if isinstance(inner, exp.AggFunc) or inner.find(exp.AggFunc): return '聚合'
    if not isinstance(inner, exp.Column): return '其他表达式'
    c = inner.name.lower()
    order = {o.this.name.lower() for o in (s.args.get('order').expressions if s.args.get('order') else []) if isinstance(o.this, exp.Column)}
    group = {g.name.lower() for g in (s.args.get('group').expressions if s.args.get('group') else []) if isinstance(g, exp.Column)}
    if c in order: return '排序键'
    if c in eq_filter_cols(s): return '等值过滤列'
    if c in group: return '分组键'
    if c.endswith('id') or c == 'id': return 'id列'
    return '其他列'


def drop(sql, pred):
    """删除满足 pred(s, e) 的 SELECT 项(至少保留一项、不删聚合);不适用返回 None。"""
    s = sel(sql)
    if s is None: return None
    ex = list(s.expressions)
    if len(ex) < 2 or any(isinstance(e, exp.Star) for e in ex): return None
    keep = [e for e in ex if not pred(s, e)]
    if not keep or len(keep) == len(ex): return None
    s.set('expressions', keep)
    return s.sql(dialect='sqlite')


def bare(e):
    inner = e.this if isinstance(e, exp.Alias) else e
    return inner if isinstance(inner, exp.Column) else None


RULES = {
    'S1 删只在排序里用到的非聚合列(问句未提及)': lambda q: (lambda s, e: bare(e) is not None and role(s, e) == '排序键' and s.args.get('limit') is None
                                                         and not mentioned(bare(e).name, q)),
    'S1L 同上·带 LIMIT': lambda q: (lambda s, e: bare(e) is not None and role(s, e) == '排序键' and s.args.get('limit') is not None
                                  and not mentioned(bare(e).name, q)),
    'S2 删等值过滤列(问句未提及)': lambda q: (lambda s, e: bare(e) is not None and bare(e).name.lower() in eq_filter_cols(s) and not mentioned(bare(e).name, q)),
    'S2u 删等值过滤列(无条件)': lambda q: (lambda s, e: bare(e) is not None and bare(e).name.lower() in eq_filter_cols(s)),
    'S3 删 id 列(问句未提及 id)': lambda q: (lambda s, e: bare(e) is not None and (bare(e).name.lower().endswith('id')) and 'id' not in toks(q)
                                          and 'ids' not in toks(q)),
}


def main():
    O = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{TAG}{r}/traces.jsonl'))} for r in POOL]
    keys = sorted(O[0], key=lambda k: (int(k[0]), k[1]))
    Q = {k: O[0][k]['question'] for k in keys}; G = {k: (O[0][k]['gold'], O[0][k]['db_id']) for k in keys}
    V = {}
    for k in keys:
        db = G[k][1]; sq = [t[k]['pred_sql'] or '' for t in O]; grp = {}
        for i, s in enumerate(sq):
            g = SR.sig(s, db, 'sparc')
            if g is not None: grp.setdefault(g, []).append(i)
        v = sq[min(grp[max(grp, key=lambda x: (len(grp[x]), -min(grp[x])))])] if grp else sq[0]
        V[k] = h1b(v, Q[k], True) or v
    cand = {(name, k): out for name, f in RULES.items() for k in keys if (out := drop(V[k], f(Q[k])))}
    jobs = sorted({(V[k], G[k][1]) for k in keys} | {G[k] for k in keys} | {(s, G[k][1]) for (n, k), s in cand.items()})
    with ProcessPoolExecutor(20) as ex: R = dict(zip(jobs, ex.map(rows, jobs, chunksize=16)))
    ok = lambda s, k: (p := R[(s, G[k][1])]) is not None and (g := R[G[k]]) is not None and canon(p) == canon(g)
    wrong = [k for k in keys if not ok(V[k], k)]
    cat = Counter(); extra_role = Counter()
    for k in wrong:
        p, g = R[(V[k], G[k][1])], R[G[k]]
        if p is None or g is None or not p or not g: cat['空/报错'] += 1; continue
        np_, ng = len(p[0]), len(g[0]); cg = canon(g)
        if np_ > ng and np_ <= 6 and any(canon([tuple(r[i] for i in c) for r in p]) == cg for c in itertools.combinations(range(np_), ng)):
            cat['多列(含gold全部列)'] += 1
            s = sel(V[k])
            if s is not None:
                for c in itertools.combinations(range(np_), ng):
                    if canon([tuple(r[i] for i in c) for r in p]) == cg:
                        for i in set(range(np_)) - set(c):
                            if i < len(s.expressions): extra_role[role(s, s.expressions[i])] += 1
                        break
        elif np_ < ng and ng <= 6 and any(canon(p) == canon([tuple(r[i] for i in c) for r in g]) for c in itertools.combinations(range(ng), np_)):
            cat['少列(gold含预测全部列)'] += 1
        elif np_ == ng: cat['同列数·取值不同'] += 1
        else: cat['列数不同·取值也不同'] += 1
    print(f'== {SPLIT}  池(简化多数票 + H1b)QM {100*(1-len(wrong)/len(keys)):.2f}  答错 {len(wrong)} 轮')
    for c, m in cat.most_common(): print(f'   {c:<16} {m:>4}  ({100*m/len(wrong):.1f}%)')
    print('   多列轮中多出列的角色:', dict(extra_role.most_common()))
    print('-- 候选删列规则(触发 / 修好 / 改坏 / 修好占比)')
    for name in RULES:
        fire = [k for (n, k) in cand if n == name]
        fx = sum(ok(cand[(name, k)], k) and not ok(V[k], k) for k in fire); br = sum(ok(V[k], k) and not ok(cand[(name, k)], k) for k in fire)
        fo = [k for k in fire if k[1] > 0]
        print(f'   {name:<34} 触发 {len(fire):>4}(追问 {len(fo)})  修好 {fx:>3}  改坏 {br:>3}  {100*fx/max(fx+br,1):.0f}%')


if __name__ == '__main__':
    main()
