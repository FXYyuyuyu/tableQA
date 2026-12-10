#!/usr/bin/env python3
"""e112-诊断:错误候选"只改一个决策"能否变对(dev 8B 缓存,离线,描述性;用 gold 定向,不进入选择)。

对每条错误候选 SQL(同轮去重),逐个施加一种单点语义编辑,执行后与 gold 比:
  表角色    : 把一列换成同表中引用同一主键的兄弟外键列(SourceAirport ↔ DestAirport)
  同表换列  : WHERE 中带字面量的条件,把列换成同表另一列
  取值      : 字符串条件换成该列库内、且在截至本轮问句中出现过的另一个取值
  类型      : 数值列上的字符串字面量 '32' → 32
  删条件    : 删掉一个 WHERE 条件
  补前轮条件: 把上一轮 gold 的单列条件补进主查询 WHERE(表须在本候选中唯一出现)
  反连接    : INNER JOIN + 被连表列 IS NULL(恒空)→ LEFT JOIN
原库结果一致后再用 test-suite(ex_correct)确认,只统计确认通过的编辑。
另记:修好"同表换列 / 表角色"的那一处,字面量是否出现在提示词的 3 行示例里、是否在错列 / 对列的库内取值中。"""
import json, os, re, sys, io, contextlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, REPO + '/src')
from mtsql.common import bootstrap_paths
bootstrap_paths()
from t2sql import executor
from t2sql.genutil import ex_correct
import sqlglot
from sqlglot import exp
HERE = os.path.dirname(os.path.abspath(__file__))

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
POS = {(r['dialog_id'], r['turn_id']): t for t, r in enumerate(R)}
DQ = defaultdict(dict)
for r in R: DQ[r['dialog_id']][r['turn_id']] = r['question']

SCH = {}
for d in json.load(open('data/sparc/tables.json')):
    tabs = [t.lower() for t in d['table_names_original']]; names = d['column_names_original']
    cols = defaultdict(list); ctype = {}
    for i, (ti, cn) in enumerate(names):
        if ti >= 0: cols[tabs[ti]].append(cn); ctype[(tabs[ti], cn.lower())] = d['column_types'][i]
    grp = defaultdict(list)
    for a, b in d['foreign_keys']: grp[(tabs[names[a][0]], b)].append(names[a][1])
    sib = defaultdict(set)
    for (ta, _), cs in grp.items():
        for c in cs:
            for c2 in cs:
                if c2.lower() != c.lower(): sib[(ta, c.lower())].add(c2)
    SCH[d['db_id']] = dict(cols=cols, ctype=ctype, sib=sib)


def flat_and(n):
    if isinstance(n, exp.And): return flat_and(n.this) + flat_and(n.expression)
    if isinstance(n, exp.Paren): return flat_and(n.this)
    return [n]


def scope_of(sel):
    amap, direct = {}, []
    items = []
    frm = sel.args.get('from') or sel.args.get('from_')
    if frm is not None: items.append(frm.this)
    for j in sel.args.get('joins') or []: items.append(j.this)
    for it in items:
        if isinstance(it, exp.Table) and it.name:
            nm = it.name.lower(); amap[it.alias_or_name.lower()] = nm; amap[nm] = nm; direct.append(nm)
    return amap, direct


def col_table(c, db):
    q = (c.table or '').lower(); nm = c.name.lower(); s = c.find_ancestor(exp.Select)
    while s is not None:
        amap, direct = scope_of(s)
        if q:
            if q in amap: return amap[q]
        else:
            hit = [t for t in direct if nm in {x.lower() for x in SCH[db]['cols'].get(t, [])}]
            if len(hit) == 1: return hit[0]
            if len(direct) == 1: return direct[0]
        s = s.find_ancestor(exp.Select)
    return None


DOM = {}
def domain(db, tab, col):
    k = (db, tab, col.lower())
    if k not in DOM:
        e = executor.run(f'SELECT DISTINCT "{col}" FROM "{tab}" LIMIT 5000', db)
        DOM[k] = {} if e.status != 'ok' else {str(r[0]).strip().lower(): r[0] for r in e.rows if r and r[0] is not None}
    return DOM[k]


def main_select(a):
    n = a
    while isinstance(n, (exp.Union, exp.Except, exp.Intersect, exp.Subquery)): n = n.this
    return n if isinstance(n, exp.Select) else None


def S(b): return b.sql(dialect='sqlite')


def edits(sql, db, qs, prev_gold):
    try: a = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return []
    if a is None: return []
    sch = SCH[db]; out = []
    cols = list(a.find_all(exp.Column)); kid = {id(c): i for i, c in enumerate(cols)}
    for k, c in enumerate(cols):
        if not c.name or isinstance(c.this, exp.Star): continue
        T = col_table(c, db)
        for s in sorted(sch['sib'].get((T, c.name.lower()), ())) if T else ():
            b = a.copy(); list(b.find_all(exp.Column))[k].set('this', exp.to_identifier(s))
            out.append(('表角色', dict(T=T, frm=c.name.lower(), to=s.lower()), S(b)))
    wheres = list(a.find_all(exp.Where))
    for wi, w in enumerate(wheres):
        atoms = flat_and(w.this)
        for ai, at in enumerate(atoms):
            if at.find(exp.Select) is not None: continue
            ac = list(at.find_all(exp.Column)); lits = list(at.find_all(exp.Literal))
            # 删条件
            b = a.copy(); bw = list(b.find_all(exp.Where))[wi]; bat = flat_and(bw.this)
            rest = [x for i, x in enumerate(bat) if i != ai]
            if rest:
                bw.set('this', exp.and_(*[x.copy() for x in rest]))
            else:
                bw.pop()
            out.append(('删条件', dict(atom=at.sql()), S(b)))
            if len(ac) != 1 or not lits: continue
            c = ac[0]; T = col_table(c, db); n = c.name.lower(); k = kid[id(c)]
            if not T: continue
            litv = [str(l.this) for l in lits]
            for m in sch['cols'].get(T, []):
                if m.lower() == n or m in sch['sib'].get((T, n), ()): continue
                b = a.copy(); list(b.find_all(exp.Column))[k].set('this', exp.to_identifier(m))
                out.append(('同表换列', dict(T=T, frm=n, to=m.lower(), lit=litv), S(b)))
            li = [i for i, x in enumerate(a.find_all(exp.Literal)) if any(x is l for l in lits)]
            if len(lits) == 1 and lits[0].is_string:
                v = str(lits[0].this).strip().lower().strip('%')
                for u, orig in domain(db, T, n).items():
                    if len(u) >= 2 and u != v and isinstance(orig, str) and \
                            re.search(rf'(?<![a-z0-9]){re.escape(u)}(?![a-z0-9])', qs):
                        b = a.copy(); list(b.find_all(exp.Literal))[li[0]].replace(exp.Literal.string(orig.strip()))
                        out.append(('取值', dict(T=T, col=n, frm=v, to=u), S(b)))
                if sch['ctype'].get((T, n)) == 'number' and re.fullmatch(r'-?\d+(\.\d+)?', v):
                    b = a.copy(); list(b.find_all(exp.Literal))[li[0]].replace(exp.Literal.number(v))
                    out.append(('类型', dict(T=T, col=n, v=v), S(b)))
    # 反连接写法
    for si, sel in enumerate(a.find_all(exp.Select)):
        amap, _ = scope_of(sel)
        wh = sel.args.get('where')
        if wh is None: continue
        nulls = {(x.this.table or '').lower() for x in wh.find_all(exp.Is)
                 if isinstance(x.this, exp.Column) and isinstance(x.expression, exp.Null)}
        for ji, j in enumerate(sel.args.get('joins') or []):
            if j.args.get('side') or not isinstance(j.this, exp.Table): continue
            if j.this.alias_or_name.lower() in nulls:
                b = a.copy(); list(list(b.find_all(exp.Select))[si].args['joins'])[ji].set('side', 'LEFT')
                out.append(('反连接', dict(tab=j.this.name.lower()), S(b)))
    # 补前轮条件
    ms = main_select(a)
    if prev_gold and ms is not None:
        try: pg = sqlglot.parse_one(prev_gold, read='sqlite')
        except Exception: pg = None
        if pg is not None:                       # gold 的 "Africa" 被解析成列名 → 还原为字符串
            allc = {x.lower() for cs in SCH[db]['cols'].values() for x in cs}
            for c in list(pg.find_all(exp.Column)):
                if not c.table and c.this.args.get('quoted') and c.name.lower() not in allc:
                    c.replace(exp.Literal.string(c.name))
        pms = main_select(pg) if pg is not None else None
        pw = pms.args.get('where') if pms is not None else None
        if pw is not None:
            amap, direct = scope_of(ms)
            inst = Counter(direct)
            for at in flat_and(pw.this):
                ac = list(at.find_all(exp.Column))
                outer = [i for i, c in enumerate(ac) if c.find_ancestor(exp.Select) is pms]   # 子查询内部的列不改
                if len(outer) != 1: continue
                T = col_table(ac[outer[0]], db)
                if not T or inst.get(T) != 1: continue
                alias = next((al for al, t in amap.items() if t == T and al != T), T)
                nat = at.copy(); list(nat.find_all(exp.Column))[outer[0]].set('table', exp.to_identifier(alias))
                b = a.copy(); bms = main_select(b); bw = bms.args.get('where')
                bms.where(nat, append=True, copy=False) if bw is not None else bms.where(nat, copy=False)
                out.append(('补前轮条件', dict(atom=nat.sql()), S(b)))
    return out


def sig(sql, db):
    e = executor.run(sql, db)
    if e.status != 'ok': return None
    return (len(e.columns), tuple(sorted((tuple(map(repr, r)) for r in e.rows))))


def work(job):
    t, sql = job
    r = R[t]; db = r['db_id']
    gs = sig(r['gold'], db)
    if gs is None: return t, sql, 'gold 执行失败', []
    qs = ' || '.join(DQ[r['dialog_id']][k].lower() for k in sorted(DQ[r['dialog_id']]) if k <= r['turn_id'])
    tp = POS.get((r['dialog_id'], r['turn_id'] - 1))
    prev_gold = R[tp]['gold'] if tp is not None else None
    hits = []; seen = set()
    for cat, info, esql in edits(sql, db, qs, prev_gold):
        if esql in seen or esql == sql: continue
        seen.add(esql)
        if sig(esql, db) == gs and ex_correct(esql, r['gold'], db):
            hits.append((cat, info, esql))
    return t, sql, 'ok', hits


if __name__ == '__main__':
    jobs = []
    for t, r in enumerate(R):
        seen = set()
        for c in r['cands']:
            if c['ts'] or not c['sql'] or c['sql'] in seen: continue
            seen.add(c['sql']); jobs.append((t, c['sql']))
    print(f'错误候选(同轮去重){len(jobs)} 条', flush=True)
    with ProcessPoolExecutor(max_workers=20) as ex:
        res = list(ex.map(work, jobs, chunksize=4))
    json.dump([dict(t=t, sql=s, st=st, hits=h) for t, s, st, h in res],
              open(os.path.join(HERE, 'one_edit.json'), 'w'), ensure_ascii=False, indent=1)
    print('写出 one_edit.json')
