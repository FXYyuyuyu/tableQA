#!/usr/bin/env python3
"""e255 用户第 4 / 6 点 J5(零 GPU)。
第 4 点 执行结果逻辑关系校验(不给模型看,只剔除候选):先测 gold 自身是否满足预期关系(gold 遵守率 = 校验不误杀正确候选的上限)。
  R-sub  问句含 only/just/among/of those/of them/which of/exclude/except → 本轮结果 ⊆ 上一轮结果(同列数时按行;否则按本轮第 1 列 ⊆ 上一轮任一列)
  R-dis  问句含 other/others/rest/remaining/apart from/besides → 本轮结果 ∩ 上一轮结果 = ∅
  R-col  问句含 each/per/for every → 本轮列数 ≠ 上一轮列数
  并在 train 池候选上测:规则开火时候选答错率、剔除后投票 赢/输。
第 6 点 schema 约束修复:池候选执行报错的类型分布(no such column / no such table / 其他),
  对 no such column/table 做 schema 模糊匹配(编辑距离 ≤2,唯一最近)替换后能否执行、是否答对。用法:rel_schema_j5.py train|dev"""
import json, os, re, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths, db_path; bootstrap_paths()
from mtsql.execution import executor
from mtsql.data.loader import load_dialogues
import sync_run as SR

SPLIT = sys.argv[1] if len(sys.argv) > 1 else 'train'
POOL = {'train': [f'e247t5_{r}' for r in ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit']],
        'dev': [f'e241_{r}' for r in ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']]}[SPLIT]
SUB = re.compile(r"\b(only|just|among|of those|of them|of these|which of|exclude|excluding|except)\b", re.I)
DIS = re.compile(r"\b(other|others|rest|remaining|apart from|besides)\b", re.I)
COL = re.compile(r"\b(each|per|for every)\b", re.I)
TB = {t['db_id']: t for t in json.load(open('data/sparc/tables.json'))}


def rows(sql, db):
    r = executor.run(sql or '', db_path('sparc', db))
    return (r.status, r.error or '', [tuple(map(repr, x)) for x in (r.rows or [])], len(r.columns or [])) if r else ('err', '', [], 0)


def rel(cur, prev):
    """返回 (sub, dis, ncol_diff);cur/prev = (rows, ncol)。"""
    (cr, cn), (pr, pn) = cur, prev
    if cn == pn: sub = set(cr) <= set(pr); dis = not (set(cr) & set(pr))
    else:
        pv = {v for row in pr for v in row}; c1 = {row[0] for row in cr} if cr else set()
        sub = c1 <= pv; dis = not (c1 & pv)
    return sub, dis, cn != pn


def lev(a, b):
    a, b = a.lower(), b.lower(); d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[-1]


def fix(sql, db, err):
    m = re.search(r'no such (column|table): ([\w\.]+)', err)
    if not m: return None
    kind, name = m.group(1), m.group(2).split('.')[-1]
    t = TB[db]
    pool = [x for x in t['table_names_original']] if kind == 'table' else sorted({c for _, c in t['column_names_original'] if c != '*'})
    ds = sorted((lev(name, x), x) for x in pool)
    if not ds or ds[0][0] > 2 or (len(ds) > 1 and ds[1][0] == ds[0][0]): return None
    return re.sub(rf'\b{re.escape(name)}\b', ds[0][1], sql)


def main():
    # —— 第 4 点:gold 遵守率 ——
    D = load_dialogues('sparc', SPLIT); G = Counter()
    for d in D:
        it = d['interaction']; db = d['database_id']
        for j in range(1, len(it)):
            q = it[j]['utterance']; fl = [n for n, rx in (('R-sub', SUB), ('R-dis', DIS), ('R-col', COL)) if rx.search(q)]
            if not fl: continue
            c, p = rows(it[j]['query'], db), rows(it[j - 1]['query'], db)
            if c[0] != 'ok' or p[0] != 'ok' or not c[2]: continue
            sub, dis, cd = rel((c[2], c[3]), (p[2], p[3]))
            for n in fl:
                G[n, 'n'] += 1; G[n, 'ok'] += {'R-sub': sub, 'R-dis': dis, 'R-col': cd}[n]
    print(f'== {SPLIT} 第 4 点:gold 满足预期关系的比例(= 用作剔除时不误杀正确候选的上限)')
    for n in ('R-sub', 'R-dis', 'R-col'): print(f'   {n}:适用 {G[n, "n"]} 轮,gold 满足 {100*G[n, "ok"]/max(G[n, "n"],1):.1f}%')
    # —— 第 6 点:池候选报错类型与模糊修复 ——
    T = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))} for r in POOL]
    E = Counter(); fixed = []
    for c, tr in enumerate(T):
        for k, t in tr.items():
            st, err, _, _ = rows(t['pred_sql'], t['db_id'])
            if st == 'ok': continue
            typ = 'no such column' if 'no such column' in err else 'no such table' if 'no such table' in err else ('空 SQL' if not (t['pred_sql'] or '').strip() else '其他')
            E[typ] += 1
            if typ.startswith('no such'):
                s2 = fix(t['pred_sql'], t['db_id'], err)
                if s2 and rows(s2, t['db_id'])[0] == 'ok': fixed.append((s2, t['gold'], t['db_id']))
    print(f'== {SPLIT} 第 6 点:池 8 链候选报错 {sum(E.values())} 个 / {sum(len(t) for t in T)}:' + ', '.join(f'{k} {v}' for k, v in E.most_common()))
    if SPLIT == 'train':
        import nodistinct as N
        from transform_probe import canon
        okf = lambda a: (lambda p, g: p is not None and g is not None and canon(p) == canon(g))(N.job((a[0], a[2]))[1], N.job((a[1], a[2]))[1])
    else:
        from first_error import ts
        okf = lambda a: bool(ts(a))
    print(f'   模糊匹配(编辑距离 ≤2、唯一最近)修复后可执行 {len(fixed)} 个,其中答对 {sum(okf(a) for a in fixed)}')


if __name__ == '__main__':
    main()
