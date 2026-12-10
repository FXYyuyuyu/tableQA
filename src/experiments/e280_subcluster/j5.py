#!/usr/bin/env python3
"""e280 J5:获胜簇(原库执行结果相同)内按"推理时可造的副本"细分子簇 —— 副本只用本轮 8 个候选 SQL 的字面值 + 原库取值(不碰 gold)。
标签:train = 自造测试库口径(e278 ts_labels_train.json,评测用);dev = 官方测试库。
报:簇内有 ≥2 种写法的轮、细分出 ≥2 个子簇的轮;现役代表 / 最大子簇 / 任一子簇 的正确率;差异类型(重数 / 分组键 / LIMIT 并列 / 其他)及每类 gold 偏向哪一侧。"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e278_train_testsuite')]
import sel as S
import gen as G
from eval.exec_eval import postprocess, remove_distinct
import sqlglot
from sqlglot import exp
K = 8


def canon(rows): return tuple(sorted(tuple(sorted(map(repr, r))) for r in rows))


def ex(con, sql):
    try: return canon(con.execute(remove_distinct(postprocess(sql))).fetchall())
    except Exception: return None


def gcols(sql):
    try:
        a = sqlglot.parse_one(sql.replace('"', "'"), read='sqlite'); s = a if isinstance(a, exp.Select) else a.find(exp.Select)
        g = s.args.get('group') if s else None
        return tuple(sorted(c.name.lower() for c in g.expressions)) if g else ()
    except Exception: return ()


def work(a):
    key, db, sqls, allsql = a
    lits = G.sql_literals(allsql)
    cons = []
    for k in range(K):
        try: cons.append(G.build(db, lits, f'infer-{key}-{k}'))
        except Exception: pass
    sig = {s: tuple(ex(c, s) for c in cons) for s in sqls}
    for c in cons: c.close()
    return key, sig


def run(split):
    T = S.prepare('train') if split == 'train' else S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl')
    if split == 'train':
        TS = json.load(open(os.path.join(REPO, 'src/experiments/e278_train_testsuite/ts_labels_train.json')))
        for t in T:
            for c in t['cands']: c['ok'] = bool(c['sql']) and bool(TS.get('\x1f'.join((c['sql'], t['gold'], t['db'])), 0))
    jobs, meta = [], {}
    for qi, t in enumerate(T):
        info = {}; ch = S.select(t, info=info)
        if 'win' not in info: continue
        cands = [dict(c) for c in t['cands']]
        if t.get('route') and t['route']['sql']: cands[0] = dict(t['route'], slot=0)
        mem = [cands[j] for j in info['groups'][info['win']]]
        sqls = sorted({c['sql'] for c in mem})
        if len(sqls) < 2: continue
        meta[qi] = (ch, mem); jobs.append((qi, t['db'], sqls, [c['sql'] for c in cands if c['sql']]))
    with ProcessPoolExecutor(20) as exe: SIG = dict(exe.map(work, jobs, chunksize=2))
    c = Counter(); typ = Counter(); out = {}
    for qi, (ch, mem) in meta.items():
        t = T[qi]; sig = SIG[qi]
        sub = defaultdict(list)
        for m in mem: sub[sig[m['sql']]].append(m)
        c['簇内≥2 写法'] += 1
        if len(sub) < 2: c['副本上不再细分'] += 1; continue
        c['细分出≥2 子簇'] += 1
        okc = ch['ok']; anyok = any(m['ok'] for m in mem)
        big = max(sub.values(), key=lambda v: (len(v), -min(x['slot'] for x in v)))
        top2 = sorted(sub.values(), key=len, reverse=True)
        tie = len(top2) > 1 and len(top2[0]) == len(top2[1])
        rep_big = S.stage2(big, t['db'])
        c['现役代表对'] += okc; c['任一子簇对'] += anyok; c['最大子簇代表对'] += rep_big['ok']; c['最大子簇平票'] += tie
        c['改最大子簇 赢'] += rep_big['ok'] and not okc; c['改最大子簇 输'] += okc and not rep_big['ok']
        # 差异类型:现役代表所在子簇 vs 另一最大子簇
        cur = next((k for k, v in sub.items() if any(x['sql'] == ch['sql'] for x in v)), None)
        if cur is None: c['提交不在胜簇(空结果回退)'] += 1; continue
        alt = max((k for k in sub if k != cur), key=lambda k: len(sub[k]))
        a_sql, b_sql = ch['sql'], sub[alt][0]['sql']; ty = '其他(行集合不同)'
        for va, vb in zip(cur, alt):
            if va is None or vb is None or va == vb: continue
            if set(va) == set(vb): ty = '重数不同'
            elif gcols(a_sql) != gcols(b_sql) and gcols(a_sql) and gcols(b_sql): ty = '分组键不同'
            elif re.search(r'(?i)\blimit\s+\d+', a_sql + b_sql): ty = 'LIMIT 并列 / 排序'
            break
        okb = any(x['ok'] for x in sub[alt])
        # 规则效果(只在该类型开火;改成另一子簇的代表)
        rep_alt = S.stage2(sub[alt], t['db'])
        def eff(nm, switch):
            if not switch: return
            c[(nm, '开火')] += 1; c[(nm, '赢')] += rep_alt['ok'] and not okc; c[(nm, '输')] += okc and not rep_alt['ok']
        if ty == '重数不同':
            na = sum(len(v or ()) for v in cur); nb = sum(len(v or ()) for v in alt)
            eff('M 规则:选行数更多(多重集)一侧', nb > na)
            eff('M 反向:选行数更少(集合)一侧', nb < na)
        if ty == '分组键不同':
            def namegroup(q):
                try:
                    a = sqlglot.parse_one(q.replace('"', "'"), read='sqlite'); s_ = a if isinstance(a, exp.Select) else a.find(exp.Select)
                    na = [e for e in s_.expressions if not e.find(exp.AggFunc) and isinstance(e, exp.Column)]
                    return bool(na) and any(e.name.lower() in gcols(q) for e in na)
                except Exception: return False
            eff('G 规则:选按所选列分组一侧', namegroup(b_sql) and not namegroup(a_sql))
            eff('G 反向:选按主键分组一侧', namegroup(a_sql) and not namegroup(b_sql))
        typ[(ty, '现役对' if okc else ('另一子簇对' if okb else '都错'))] += 1
        if ty == '重数不同':
            # 哪一侧行数更少(集合语义)
            na = sum(len(v or ()) for v in cur); nb = sum(len(v or ()) for v in alt)
            fewer_ok = okc if na < nb else okb
            typ[('重数不同:行更少(集合语义)一侧对', fewer_ok)] += 1
    print(f'== {split}:' + ', '.join(f'{k} {v}' for k, v in c.items()))
    for k, v in sorted(typ.items(), key=str): print('   ', k, v)


if __name__ == '__main__':
    for sp in ('train', 'dev'): run(sp)
