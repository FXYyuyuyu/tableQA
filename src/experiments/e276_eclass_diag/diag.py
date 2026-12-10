#!/usr/bin/env python3
"""e276 E 类(原库对、测试库错)差异诊断:提交与 gold 在官方测试库副本上逐个执行(同官方:postprocess + 删 DISTINCT、多重集、列可置换、gold 有 ORDER BY 时行序有关),
找出结果不同的副本并归因:
  重数不同 = 去重后行集合相同、出现次数不同(集合语义 vs 多重集语义:INTERSECT vs IN、连接产生重复);
  LIMIT 处并列 = 去掉 LIMIT 后两者结果一致(只是并列 / 排序不稳时取到的行不同);
  分组键不同 = 两者 GROUP BY 列不同且行数不同(重名被合并 / 拆开);
  空表或 NULL = 一方为空或含 NULL 而另一方不同;
  行集合不同 = 其余(条件 / 连接 / 投影语义不同)。用法:diag.py"""
import json, os, re, sys, sqlite3, time
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from eval.exec_eval import postprocess, remove_distinct, result_eq
import sqlglot
from sqlglot import exp
OUT = 'src/experiments/e160_shape_values/out'
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
lines = [l.rstrip('\n') for l in open(f'{OUT}/pred_e268_B.sql', encoding='utf-8')]; it = iter(lines); PRED = []
for i in range(max(by) + 1):
    if i > 0: next(it)
    for j in sorted(by.get(i, {})): PRED.append(next(it))
f = lambda p: {tuple(map(int, m)) for m in re.findall(r'EX fail\nid: (\d+)-(\d+)', open(p).read())}
TSF, EXF = f(f'{OUT}/dev_ts_e268_B.txt'), f(f'{OUT}/dev_ex_e268_B.txt')
K = [(int(r['dialog_id']), r['turn_id']) for r in R]
w = Counter(d for d, t in TSF); one = {d for d, c in w.items() if c == 1}


def run(path, sql):
    try:
        con = sqlite3.connect(f'file:{path}?mode=ro', uri=True); con.text_factory = lambda b: str(b, 'utf-8', 'ignore')
        t0 = time.time(); con.set_progress_handler(lambda: 1 if time.time() - t0 > 10 else 0, 10000)
        rows = con.execute(sql).fetchall(); con.close(); return rows
    except Exception as e: return None


def groupcols(sql):
    try:
        a = sqlglot.parse_one(sql.replace('"', "'"), read='sqlite'); s = a if isinstance(a, exp.Select) else a.find(exp.Select)
        g = s.args.get('group') if s else None
        return tuple(sorted(c.name.lower() for c in g.expressions)) if g else None
    except Exception: return None


nolimit = lambda s: re.sub(r'(?is)\s+limit\s+\d+\s*$', '', s.strip().rstrip(';'))
canon = lambda rows: sorted(map(lambda r: tuple(sorted(map(repr, r))), rows))
res = Counter(); ex = defaultdict(list); nvar = []
for q, k in enumerate(K):
    if k not in TSF or k in EXF: continue
    db = R[q]['db_id']; p = remove_distinct(postprocess(PRED[q])); g = remove_distinct(postprocess(R[q]['gold']))
    om = 'order by' in g.lower(); d = f'data/sparc/database-testsuite/{db}'
    diffs = []
    for fn in sorted(os.listdir(d)):
        if not fn.endswith('.sqlite'): continue
        rp, rg = run(f'{d}/{fn}', p), run(f'{d}/{fn}', g)
        if rp is None or rg is None:
            if rp is None and rg is not None: diffs.append((fn, '提交执行失败', rp, rg))
            continue
        if not result_eq(rp, rg, om): diffs.append((fn, None, rp, rg))
    nvar.append(len(diffs))
    if not diffs: res['测试库上未复现差异'] += 1; continue
    fn, tag, rp, rg = diffs[0]
    if tag is None:
        if set(canon(rp)) == set(canon(rg)): tag = '重数不同(集合 vs 多重集)'
        elif re.search(r'(?i)\blimit\s+\d+\s*$', g.strip()) or re.search(r'(?i)\blimit\s+\d+\s*$', p.strip()):
            fp, fg = run(f'{d}/{fn}', nolimit(p)), run(f'{d}/{fn}', nolimit(g))
            tag = 'LIMIT 处并列 / 排序不稳' if fp is not None and fg is not None and result_eq(fp, fg, False) else '行集合不同(条件 / 连接 / 投影)'
        elif groupcols(p) != groupcols(g) and groupcols(p) and groupcols(g) and len(rp) != len(rg): tag = '分组键不同(重名合并 / 拆开)'
        elif (not rp) != (not rg) or any(v is None for r_ in rp + rg for v in r_): tag = '空表或 NULL'
        else: tag = '行集合不同(条件 / 连接 / 投影)'
    res[tag] += 1; res[('只错一轮', tag)] += k[0] in one
    ex[tag].append(f'[{db}] {R[q]["question"]}\n   gold: {R[q]["gold"]}\n   提交: {PRED[q]}\n   首个不同副本 {fn}:提交 {len(rp or [])} 行 / gold {len(rg or [])} 行;不同副本数 {len(diffs)}')
print(f'E 类 {sum(1 for q, k in enumerate(K) if k in TSF and k not in EXF)} 轮;不同副本数中位 {sorted(nvar)[len(nvar)//2]}')
for k_, v in sorted(res.items(), key=lambda x: str(x)): print(' ', k_, v)
with open('src/experiments/e276_eclass_diag/cases.txt', 'w') as fo:
    for t, L in ex.items(): fo.write(f'### {t}({len(L)})\n' + '\n'.join(L) + '\n')
