"""e126 自包含的池选择器(收空版 A 口径):执行签名聚类 → 最大簇 → 簇内列名多数票 → 形式规则 → 槽位优先序。
与 deployment_stack/README §3 第二、四(不含剪枝/P4)、五阶段一致;用于在线提交历史与离线估计。"""
import os, re
from collections import Counter, defaultdict
import numpy as np
from mtsql.execution import executor

SIGN = np.array([-1, 1, 1, -1, -1, 1], float)


def dbp(db):
    return os.path.join('data', 'sparc', 'database', db, db + '.sqlite')


def exq(sql, db):
    e = executor.run(sql or '', dbp(db))
    if e.status != 'ok':
        return None
    cols = tuple(c.lower() for c in e.columns)
    sig = (tuple(sorted(e.rows)), len(cols)) if e.rows else ((), cols)
    return dict(sig=sig, cols=cols, n=e.n_rows)


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


def select(sqls, db):
    """sqls: 按槽位优先序排列的候选 SQL 列表。返回 (选中槽位, 簇信息)。"""
    g = defaultdict(list)
    for j, s in enumerate(sqls):
        e = exq(s, db)
        if e is not None:
            g[e['sig']].append(j)
    if not g:
        return 0, dict(n_clusters=0, size=0)
    s_ = max(g, key=lambda k: (len(g[k]), -min(g[k])))
    mem = g[s_]
    if len(mem) > 1:
        cc = Counter(exq(sqls[j], db)['cols'] for j in mem)
        top = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [j for j in mem if exq(sqls[j], db)['cols'] == top] or mem
    pick = max(mem, key=lambda j: (float(SIGN @ form(sqls[j])), -j))
    return pick, dict(n_clusters=len(g), size=len(g[s_]))


# ---------- 配置 F 的两个选择端机制:train 证伪剪枝 + P4 空簇回退(移植自 e081_contrastive/deploy_v4.py) ----------
import json as _json, sqlite3 as _sq
_F = {}


def _rules():
    if not _F:
        IN = 'src/experiments/e081_contrastive'
        _F['RULES'] = _json.load(open(f'{IN}/_train_rules.json'))
        src = open(f'{IN}/rule_search2.py').read().split('# ---------- train ----------')[0]
        ns = {}; exec(src, ns)
        _F.update(cue_vec=ns['cue_vec'], prop_vec=ns['prop_vec'], CN=list(ns['CUES']), PROPN=ns['PROPN'])
    return _F


def _hit(question, sql, db):
    F = _rules(); e = exq(sql, db)
    cv = F['cue_vec'](question)
    pv = F['prop_vec'](sql, db, e['n'] if e else 0, len(e['cols']) if e else 0, e is not None)
    def g(vec, names, name):
        inv = name.endswith('(无)'); nm = name[:-3] if inv else name
        v = vec[names.index(nm)]; return (not v) if inv else v
    for p, n, cn, p1, p2 in F['RULES']:
        if (cn == '<any>' or g(cv, F['CN'], cn)) and g(pv, F['PROPN'], p1) and (p2 is None or g(pv, F['PROPN'], p2)):
            return True
    return False


def _k_p4(sql, db):
    try:
        con = _sq.connect(f'file:{dbp(db)}?mode=ro', uri=True)
        rs = [str(x[-1]).lower() for x in con.execute('EXPLAIN QUERY PLAN ' + sql).fetchall()]
        con.close()
    except Exception:
        rs = []
    seq = tuple(m.group(1) for x in rs
                for m in [re.search(r'\b(?:scan|search)\s+(?:table\s+)?([a-z_][a-z0-9_]*)', x)] if m)
    s = ' ' + re.sub(r'\s+', ' ', (sql or '').lower()) + ' '
    m = re.search(r'\bwhere\b(.*?)(?:\bgroup by\b|\border by\b|\blimit\b|$)', s)
    if m:
        wc = m.group(1)
        wh = (len(re.findall(r'\band\b|\bor\b', wc)) + 1,
              tuple(sorted(set(re.findall(r'(>=|<=|!=|<>|=|>|<|\blike\b|\bin\b|\bbetween\b|\bnot\b)', wc)))))
    else:
        wh = (0, ())
    return (seq, wh)


def select_f(sqls, db, question):
    """配置 F 选择端(不含 e097 否定路由这一生成端旁路):剪枝 → 最大簇 → 空簇 P4 回退 → 列名多数票 → 形式规则。"""
    g = defaultdict(list)
    for j, s in enumerate(sqls):
        e = exq(s, db)
        if e is not None:
            g[e['sig']].append(j)
    if not g:
        return 0, dict(n_clusters=0, size=0)
    n0 = len(g)
    if len(g) >= 2:
        H = {j: _hit(question, sqls[j], db) for js in g.values() for j in js}
        surv = [k for k in g if not all(H[j] for j in g[k])]
        if surv:
            g = {k: g[k] for k in surv}
    s_ = max(g, key=lambda k: (len(g[k]), -min(g[k])))
    mem = g[s_]
    if s_[0] == ():
        h = defaultdict(list)
        for js in g.values():
            for j in js:
                h[(exq(sqls[j], db)['sig'], _k_p4(sqls[j], db))].append(j)
        mem = h[max(h, key=lambda k: (len(h[k]), -min(h[k])))]
    if len(mem) > 1:
        cc = Counter(exq(sqls[j], db)['cols'] for j in mem)
        top = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [j for j in mem if exq(sqls[j], db)['cols'] == top] or mem
    pick = max(mem, key=lambda j: (float(SIGN @ form(sqls[j])), -j))
    return pick, dict(n_clusters=n0, size=len(g[s_]))
