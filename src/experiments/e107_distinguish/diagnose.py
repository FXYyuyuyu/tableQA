#!/usr/bin/env python3
"""e107 离线诊断(零模型调用):候选分歧驱动的最小区分测试 / 查询状态变化验证,值不值得做、能做到哪。

D1 失败面分型:R 正误候选在真实库上结果相同(同簇)/ X 结果不同(不同簇)
D2 理想区分数据上限:以 test-suite 实例充当"完美区分数据",胜团内按(真实库 + 实例)联合签名的多数选代表
D3 正误候选的差异维度(相对上一轮被接受 SQL 的状态变化)+ 上一轮被接受 SQL 是否正确
D4 训练集 gold:回指问句是否继承上一轮全部 WHERE 条件
D5 最小区分数据生成器原型:由差异定位变异列 → 两候选结果不同 → 贪心删行;池内多数在其上选对率;正确候选在该实例上与 gold 一致率
test-suite 实例与 gold 只用于测量,不进入任何选择。
"""
import json, os, random, re, sqlite3, sys, time
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'e105_vote_refine'))
from common import (NT, DB, QUES, GOLD, SQL, TS, SIG, OLD8B, ORIG, DLG, TURN, pick, rep, run_sql, rsig,
                    ts_instances)
import sqlglot
from sqlglot import exp
from mtsql.data.loader import load_dialogues

POOL = OLD8B
TS_CAP = 8
KEY = {(int(DLG[t]), int(TURN[t])): t for t in range(NT)}
PICK = [pick(POOL, t) for t in range(NT)]
ACC_SQL = [SQL[POOL[PICK[t][0]]][t] for t in range(NT)]
ACC_OK = [bool(TS[POOL[PICK[t][0]]][t]) for t in range(NT)]


def prev_t(t):
    return KEY.get((int(DLG[t]), int(TURN[t]) - 1))


# ------------------------------------------------------------------ SQL 结构
_AL = re.compile(r'\bt\d+\.')


def parse(sql):
    try:
        return sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception:
        return None


def top_select(tree):
    if tree is None:
        return None
    return tree if isinstance(tree, exp.Select) else tree.find(exp.Select)


def norm(e):
    return re.sub(r'\s+', ' ', _AL.sub('', e.sql(dialect='sqlite').lower())).strip()


def feats(sql):
    tree = parse(sql)
    s = top_select(tree)
    if s is None:
        return None
    conj = {}
    w = s.args.get('where')
    if w is not None:
        parts = []

        def split(e):
            if isinstance(e, exp.And):
                split(e.left); split(e.right)
            elif isinstance(e, exp.Paren):
                split(e.this)
            else:
                parts.append(e)
        split(w.this)
        for c in parts:
            conj[norm(c)] = frozenset(x.name.lower() for x in c.find_all(exp.Column))
    return dict(conj=conj, proj=frozenset(norm(e) for e in s.expressions),
                agg=any(e.find(exp.AggFunc) is not None for e in s.expressions),
                group=s.args.get('group') is not None, having=s.args.get('having') is not None,
                order=norm(s.args['order']) if s.args.get('order') else '',
                limit=norm(s.args['limit']) if s.args.get('limit') else '',
                distinct=s.args.get('distinct') is not None,
                tables=frozenset(tb.name.lower() for tb in tree.find_all(exp.Table)),
                setop=isinstance(tree, (exp.Union, exp.Intersect, exp.Except)),
                nest=sum(1 for _ in tree.find_all(exp.Select)) > 1,
                cols=frozenset(x.name.lower() for x in tree.find_all(exp.Column)))


def diff_dims(fw, fr, fp):
    if fw is None or fr is None:
        return ['解析失败'], set()
    d, dcols = [], set()
    pw, pr = set(fw['conj']), set(fr['conj'])
    if fp is not None and fp['conj']:
        pp = set(fp['conj'])
        if (pp - pw) != (pp - pr):
            d.append('继承差异')
            for k in (pp - pw) ^ (pp - pr):
                dcols |= fp['conj'][k]
        aw, ar = pw - pp, pr - pp
    else:
        aw, ar = pw, pr
    if aw != ar:
        cw = frozenset(c for k in aw for c in fw['conj'][k]); cr = frozenset(c for k in ar for c in fr['conj'][k])
        d.append('取值差异' if (cw == cr and len(aw) == len(ar)) else '新增条件差异')
        dcols |= set(cw) | set(cr)
    if fw['proj'] != fr['proj']:
        d.append('投影差异')
    if (fw['agg'], fw['group'], fw['having']) != (fr['agg'], fr['group'], fr['having']):
        d.append('聚合/分组差异')
    if fw['tables'] != fr['tables']:
        d.append('表/连接差异')
    if (fw['order'], fw['limit']) != (fr['order'], fr['limit']):
        d.append('排序限量差异')
    if fw['distinct'] != fr['distinct']:
        d.append('DISTINCT 差异')
    if (fw['setop'], fw['nest']) != (fr['setop'], fr['nest']):
        d.append('集合/嵌套差异')
    if not dcols:
        dcols = set(fw['cols']) ^ set(fr['cols']) or set(fw['cols']) | set(fr['cols'])
    return (d or ['维度外的写法差异']), dcols


# ------------------------------------------------------------------ D1 失败面
FAIL = []
for t in range(NT):
    if not any(TS[r][t] for r in POOL):
        continue
    k, best, g = PICK[t]
    if not g or TS[POOL[k]][t]:
        continue
    if any(TS[POOL[i]][t] for i in g[best]):
        typ, ri = 'R 同结果', min(i for i in g[best] if TS[POOL[i]][t])
    else:
        cs = [s for s in g if any(TS[POOL[i]][t] for i in g[s])]
        sb = max(cs, key=lambda s: (len(g[s]), -min(g[s])))
        typ, ri = 'X 不同结果', min(i for i in g[sb] if TS[POOL[i]][t])
    FAIL.append(dict(t=t, typ=typ, w=POOL[k], r=POOL[ri]))


# ------------------------------------------------------------------ D2 实例签名(并行)
def inst_work(args):
    t, routes = args
    inst = ts_instances(DB[t], TS_CAP)
    return t, {r: tuple(rsig(run_sql(p, SQL[r][t])) for p in inst) for r in routes}


# ------------------------------------------------------------------ D5 区分数据生成器
def fetch_seed(db, names, cap=200, seed=0):
    con = sqlite3.connect(f'file:{ORIG(db)}?mode=ro', uri=True)
    con.text_factory = lambda b: b.decode(errors='ignore')
    real = {r[0].lower(): r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    rng = random.Random(seed); data = {}
    for n in sorted(names):
        if n not in real:
            continue
        tn = real[n]
        info = list(con.execute(f'PRAGMA table_info("{tn}")'))
        cols = [(r[1], r[2] or '') for r in info]
        cnt = con.execute(f'SELECT COUNT(*) FROM "{tn}"').fetchone()[0]
        if cnt <= cap:
            rows = con.execute(f'SELECT * FROM "{tn}"').fetchall()
        else:
            lo, hi = con.execute(f'SELECT MIN(rowid), MAX(rowid) FROM "{tn}"').fetchone()
            ids = sorted(rng.sample(range(lo, hi + 1), min(cap * 2, hi - lo + 1)))
            rows = con.execute(f'SELECT * FROM "{tn}" WHERE rowid IN ({",".join(map(str, ids))})').fetchall()[:cap]
        data[tn] = (cols, [list(r) for r in rows])
    con.close()
    return data


def build(data, choose):
    con = sqlite3.connect(':memory:')
    for tn, (cols, _) in data.items():
        con.execute(f'CREATE TABLE "{tn}" (' + ', '.join('"' + c.replace('"', '""') + '" ' + ty for c, ty in cols) + ')')
        if choose.get(tn):
            con.executemany(f'INSERT INTO "{tn}" VALUES (' + ','.join('?' * len(cols)) + ')', choose[tn])
    return con


def exec_on(con, sql):
    try:
        t0 = time.time()
        con.set_progress_handler(lambda: 1 if time.time() - t0 > 2 else 0, 5000)
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = [tuple('' if v is None else str(v) for v in r) for r in cur.fetchall()]
        return (len(cols), len(rows), hash(tuple(sorted(rows))))
    except Exception:
        return None


def rows_on(con, sql, cap=12):
    try:
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description] if cur.description else []
        return cols, [['NULL' if v is None else str(v) for v in r] for r in cur.fetchmany(cap)]
    except Exception:
        return [], []


def content_differs(a, b):
    """区分必须落在内容上:至少一侧非空,且(列数相同时行集不同 / 列数不同时行数不同)。两个空结果只差列名不算。"""
    if a is None or b is None or max(a[1], b[1]) == 0:
        return False
    return a[2] != b[2] if a[0] == b[0] else a[1] != b[1]


def distinguish(task):
    t, w, r, dcols = task['t'], task['w'], task['r'], task['dcols']
    ws, rs, db = SQL[w][t], SQL[r][t], DB[t]
    fw, fr = feats(ws), feats(rs)
    names = set()
    for f in (fw, fr):
        if f:
            names |= set(f['tables'])
    if not names:
        names = set(re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)', (ws + ' ' + rs).lower()))
    try:
        data = fetch_seed(db, names, seed=t)
    except Exception:
        return dict(t=t, ok=False, why='种子读取失败')
    if not data:
        return dict(t=t, ok=False, why='无表')
    rng = random.Random(t)

    def differs(choose):
        con = build(data, choose)
        a, b = exec_on(con, ws), exec_on(con, rs)
        con.close()
        return content_differs(a, b)

    for trial in range(80):
        k = rng.choice([2, 3, 5, 8, 15])
        choose = {tn: [list(x) for x in rng.sample(rows, min(k, len(rows)))] for tn, (cols, rows) in data.items()}
        mode = trial % 3
        tabs = [tn for tn in choose if choose[tn]]
        if mode == 1 and tabs:                                      # 复制一行:暴露多重性
            tn = rng.choice(tabs); choose[tn].append(list(rng.choice(choose[tn])))
        elif mode == 2 and tabs:                                    # 在差异列上变异
            tn = rng.choice(tabs); cols = data[tn][0]
            idx = [i for i, (c, _) in enumerate(cols) if c.lower() in dcols] or list(range(len(cols)))
            row = rng.choice(choose[tn]); ci = rng.choice(idx)
            pool_vals = [x[ci] for x in data[tn][1]]
            v = row[ci]; op = rng.random()
            if op < 0.25:
                row[ci] = None
            elif op < 0.5 and isinstance(v, (int, float)):
                row[ci] = v + rng.choice([-1, 1])
            else:
                row[ci] = rng.choice(pool_vals)
        if not differs(choose):
            continue
        changed = True                                             # 贪心删行至最小
        while changed:
            changed = False
            for tn in list(choose):
                for i in range(len(choose[tn])):
                    cand = dict(choose); cand[tn] = choose[tn][:i] + choose[tn][i + 1:]
                    if differs(cand):
                        choose = cand; changed = True
                        break
                if changed:
                    break
        con = build(data, choose)
        sw, sr, sg = exec_on(con, ws), exec_on(con, rs), exec_on(con, GOLD[t])
        pool_sigs = [exec_on(con, SQL[x][t]) for x in POOL]
        view_w, view_r = rows_on(con, ws), rows_on(con, rs)
        con.close()
        inst = {tn: ([c for c, _ in data[tn][0]], [['NULL' if v is None else str(v) for v in row] for row in rows])
                for tn, rows in choose.items()}
        nw = sum(1 for s in pool_sigs if s is not None and s == sw)
        nr = sum(1 for s in pool_sigs if s is not None and s == sr)
        return dict(t=t, ok=True, trials=trial + 1, rows=sum(len(v) for v in choose.values()),
                    vote=('正' if nr > nw else ('误' if nw > nr else '平')),
                    r_eq_gold=(sg is not None and sg == sr), w_eq_gold=(sg is not None and sg == sw),
                    inst=inst, view_w=view_w, view_r=view_r)
    return dict(t=t, ok=False, why='80 次未找到')


if __name__ == '__main__':
    OUT = {}
    n_fail = len(FAIL)
    by_typ = Counter(f['typ'] for f in FAIL)
    print(f'【D1】基准池未收割 {n_fail} 轮:' + ' / '.join(f'{k} {v}({100*v/n_fail:.0f}%)' for k, v in by_typ.items()))
    OUT['D1'] = dict(by_typ)

    # ---- D2:理想区分数据(test-suite 实例)下,胜团内按联合签名多数选代表
    need = defaultdict(set)
    for t in range(NT):
        k, best, g = PICK[t]
        if g and len(g[best]) >= 2:
            need[t] |= {POOL[i] for i in g[best]}
    for f in FAIL:
        need[f['t']] |= {f['w'], f['r']}
    with ProcessPoolExecutor(max_workers=16) as ex:
        INST = dict(ex.map(inst_work, [(t, sorted(v)) for t, v in need.items()], chunksize=4))
    gain = harm = tie_gain = tie_harm = 0
    for t in range(NT):
        k, best, g = PICK[t]
        if not g or len(g[best]) < 2:
            continue
        sub = defaultdict(list)
        for i in g[best]:
            sub[INST[t][POOL[i]]].append(i)
        if len(sub) == 1:
            continue
        top = max(len(m) for m in sub.values())
        tops = [m for m in sub.values() if len(m) == top]
        new_ok = np.mean([TS[POOL[rep(POOL, t, m)]][t] for m in tops])
        old_ok = TS[POOL[k]][t]
        if not old_ok and new_ok > 0:
            gain += new_ok == 1; tie_gain += 0 < new_ok < 1
        if old_ok and new_ok < 1:
            harm += new_ok == 0; tie_harm += 0 < new_ok < 1
    net = gain + 0.5 * tie_gain - harm - 0.5 * tie_harm
    r_dist = sum(1 for f in FAIL if f['typ'].startswith('R') and INST[f['t']][f['w']] != INST[f['t']][f['r']])
    print(f'\n【D2】理想区分数据(test-suite 实例 ≤{TS_CAP} 个)胜团内按多数选代表:改对 {gain}(+平 {tie_gain})'
          f' / 改错 {harm}(+平 {tie_harm})⇒ 净 {net:+.1f} 轮 = {100*net/NT:+.2f}pp')
    print(f'      R 类 {by_typ["R 同结果"]} 对中,实例能把正误两候选分开的 {r_dist} 对')
    OUT['D2'] = dict(gain=gain, tie_gain=tie_gain, harm=harm, tie_harm=tie_harm, net_pp=100 * net / NT, r_separable=r_dist)

    # ---- D3:差异维度 + 上一轮锚是否正确
    dimc = {k: Counter() for k in by_typ}; single = Counter(); anchor_ok = Counter(); anchor_n = Counter()
    tasks = []
    for f in FAIL:
        t = f['t']; p = prev_t(t)
        fp = feats(ACC_SQL[p]) if p is not None else None
        dims, dcols = diff_dims(feats(SQL[f['w']][t]), feats(SQL[f['r']][t]), fp)
        f['dims'] = dims
        for d in dims:
            dimc[f['typ']][d] += 1
        single[f['typ']] += len(dims) == 1
        if p is not None:
            anchor_n[f['typ']] += 1; anchor_ok[f['typ']] += ACC_OK[p]
        tasks.append(dict(t=t, w=f['w'], r=f['r'], dcols={c.lower() for c in dcols}, typ=f['typ']))
    print('\n【D3】正误候选的差异维度(可多选;相对上一轮被接受 SQL)')
    for typ in by_typ:
        n = by_typ[typ]
        print(f'  {typ}(n={n}):' + ' / '.join(f'{d} {v}({100*v/n:.0f}%)' for d, v in dimc[typ].most_common()))
        print(f'      只差一个维度 {single[typ]}({100*single[typ]/n:.0f}%)| 有上一轮的 {anchor_n[typ]} 轮中,上一轮被接受 SQL 正确 '
              f'{anchor_ok[typ]}({100*anchor_ok[typ]/max(anchor_n[typ],1):.0f}%)')
    OUT['D3'] = {typ: dict(dims=dict(dimc[typ]), single=single[typ], anchor_ok=anchor_ok[typ], anchor_n=anchor_n[typ])
                 for typ in by_typ}

    # ---- D4:训练集 gold 上回指问句的继承
    BACK = re.compile(r'\b(these|those|them|of these|among them|of them|their|its|it|that|there|such)\b')
    REPL = re.compile(r'\b(what about|how about|instead|rather)\b')
    c_all = Counter(); c_norepl = Counter(); c_same = Counter()
    for d in load_dialogues('sparc', 'train'):
        it = d['interaction']
        for j in range(1, len(it)):
            q = ' ' + it[j]['utterance'].lower() + ' '
            if not BACK.search(q):
                continue
            fp, fc = feats(it[j - 1]['query']), feats(it[j]['query'])
            if not fp or not fc or not fp['conj']:
                continue
            kept = set(fp['conj']) <= set(fc['conj'])
            c_all[kept] += 1
            if not REPL.search(q):
                c_norepl[kept] += 1
            if fp['tables'] == fc['tables']:
                c_same[kept] += 1
    hr = lambda c: 100 * c[True] / max(c[True] + c[False], 1)
    print(f'\n【D4】训练集 gold:回指问句继承上一轮全部 WHERE 条件的成立率 {hr(c_all):.1f}%(n={sum(c_all.values())})'
          f' | 排除 what about/instead 类 {hr(c_norepl):.1f}% | 且表集合不变 {hr(c_same):.1f}%')
    OUT['D4'] = dict(all=hr(c_all), no_replace=hr(c_norepl), same_tables=hr(c_same), n=sum(c_all.values()))

    # ---- D5:区分数据生成器
    with ProcessPoolExecutor(max_workers=16) as ex:
        res = list(ex.map(distinguish, tasks, chunksize=2))
    print('\n【D5】最小区分数据生成器(种子 = 真实库相关表抽样;变异列 = 差异定位出的列;贪心删行)')
    OUT['D5'] = {}
    for typ in by_typ:
        rr = [x for x, tk in zip(res, tasks) if tk['typ'] == typ]
        ok = [x for x in rr if x['ok']]
        why = Counter(x['why'] for x in rr if not x['ok'])
        if ok:
            vote = Counter(x['vote'] for x in ok)
            print(f'  {typ}(n={len(rr)}):找到 {len(ok)}({100*len(ok)/len(rr):.0f}%)| 试探次数中位 {int(np.median([x["trials"] for x in ok]))}'
                  f' | 最小实例总行数中位 {int(np.median([x["rows"] for x in ok]))}(P90 {int(np.percentile([x["rows"] for x in ok], 90))})')
            print(f'      池内 6 候选在该实例上重投:选正 {vote["正"]} / 选误 {vote["误"]} / 平 {vote["平"]}')
            print(f'      ★正确候选在该实例上与 gold 结果一致 {sum(x["r_eq_gold"] for x in ok)}({100*np.mean([x["r_eq_gold"] for x in ok]):.0f}%)'
                  f' | 错误候选与 gold 一致 {sum(x["w_eq_gold"] for x in ok)}({100*np.mean([x["w_eq_gold"] for x in ok]):.0f}%)')
        if why:
            print('      未找到:' + ' / '.join(f'{k} {v}' for k, v in why.items()))
        OUT['D5'][typ] = dict(n=len(rr), found=len(ok),
                              rows_median=float(np.median([x['rows'] for x in ok])) if ok else None,
                              vote=dict(Counter(x['vote'] for x in ok)),
                              r_eq_gold=int(sum(x['r_eq_gold'] for x in ok)), w_eq_gold=int(sum(x['w_eq_gold'] for x in ok)))
    # ---- D6:上限与破坏。全部轮 / 票数不可信轮(胜团 ≤ 半数或平票);完美核验器 = 区分实例上与 gold 结果一致的一方
    def norm_sql(s):
        tr = parse(s)
        return norm(tr) if tr is not None else re.sub(r'\s+', ' ', (s or '').lower()).strip()

    trig = np.zeros(NT, bool); d6 = []
    for t in range(NT):
        k, best, g = PICK[t]
        if not g:
            continue
        sizes = sorted((len(m) for m in g.values()), reverse=True)
        trig[t] = sizes[0] <= len(POOL) // 2 or (len(sizes) > 1 and sizes[1] == sizes[0])
        sel = POOL[k]; p = prev_t(t)
        fp = feats(ACC_SQL[p]) if p is not None else None
        others = sorted((s for s in g if s != best), key=lambda s: (-len(g[s]), min(g[s])))
        if others:
            d = POOL[rep(POOL, t, g[others[0]])]
            d6.append(dict(t=t, w=sel, r=d, kind='X 团间(对第二大团)',
                           dcols={c.lower() for c in diff_dims(feats(SQL[sel][t]), feats(SQL[d][t]), fp)[1]}))
        ns = norm_sql(SQL[sel][t])
        for i in sorted(g[best]):
            if POOL[i] != sel and norm_sql(SQL[POOL[i]][t]) != ns:
                d6.append(dict(t=t, w=sel, r=POOL[i], kind='R 团内(对同团异写)',
                               dcols={c.lower() for c in diff_dims(feats(SQL[sel][t]), feats(SQL[POOL[i]][t]), fp)[1]}))
                break
    with ProcessPoolExecutor(max_workers=16) as ex:
        res6 = list(ex.map(distinguish, d6, chunksize=4))
    with open(os.path.join(HERE, 'pairs_d6.jsonl'), 'w', encoding='utf-8') as fo:   # 试点输入(不含 gold 以外的测量字段不进提示)
        for tk, x in zip(d6, res6):
            if x['ok']:
                fo.write(json.dumps(dict(t=tk['t'], kind=tk['kind'], w=tk['w'], r=tk['r'], trig=bool(trig[tk['t']]),
                                         inst=x['inst'], view_w=x['view_w'], view_r=x['view_r'],
                                         r_eq_gold=bool(x['r_eq_gold']), w_eq_gold=bool(x['w_eq_gold'])),
                                    ensure_ascii=False) + '\n')
    print(f'\n【D6】上限与破坏(完美核验器 = 区分实例上与 gold 一致者;找不到区分实例或两者都不一致 ⇒ 保持)。票数不可信轮 {int(trig.sum())}')
    OUT['D6'] = {}
    for kind in ('X 团间(对第二大团)', 'R 团内(对同团异写)'):
        for scope, m in (('全部轮', None), ('票数不可信轮', trig)):
            rr = [(tk, x) for tk, x in zip(d6, res6) if tk['kind'] == kind and (m is None or m[tk['t']])]
            fd = [(tk, x) for tk, x in rr if x['ok']]
            a = b = c = d = 0; e = 0.0; flip = 0
            for tk, x in fd:
                tw, tr = bool(TS[tk['w']][tk['t']]), bool(TS[tk['r']][tk['t']])
                if tw == tr:
                    continue
                flip += 1
                if x['r_eq_gold'] and not x['w_eq_gold']:
                    a += tr; b += tw
                elif x['w_eq_gold'] and not x['r_eq_gold']:
                    c += tw; d += tr
                else:
                    e += 0.5 * (int(tr) - int(tw))
            denom = (a - b) + (c - d)
            pstar = (c - d - e) / denom if denom > 0 else float('nan')
            p05 = (NT * 0.005 + c - d - e) / denom if denom > 0 else float('nan')
            print(f'  {kind}·{scope}:成对 {len(rr)},找到区分实例 {len(fd)}({100*len(fd)/max(len(rr),1):.0f}%),其中两者 TS 对错不同 {flip}')
            print(f'      TS 正确方与 gold 一致 {a + c} / TS 错误方与 gold 一致 {b + d} / 都不一致 {flip - a - b - c - d}'
                  f' ⇒ 完美核验器净 {a - b:+d} 轮 = {100*(a-b)/NT:+.2f}pp(改对 {a} / 改错 {b})')
            print(f'      不完美核验器盈亏线 p* = {100*pstar:.1f}% | 达到 +0.5pp 需准确率 {100*p05:.1f}%')
            OUT['D6'][f'{kind}|{scope}'] = dict(pairs=len(rr), found=len(fd), flip=flip, a=a, b=b, c=c, d=d, e=e,
                                                perfect_net_pp=100 * (a - b) / NT, pstar=pstar, p_for_05=p05)

    json.dump(OUT, open(os.path.join(HERE, 'diagnose.json'), 'w'), ensure_ascii=False, indent=1,
              default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print('\n写出', os.path.join(HERE, 'diagnose.json'))
