#!/usr/bin/env python3
"""训练集标定(二):只用与候选无关的局部证据信号(全部来自 SParC train,不看 dev)。
(a) 问句中出现"上一轮已约束列"的另一个取值(查库)→ 替换信号;按追问类别重算继承 / 丢弃的精度
(b) 候选 WHERE 字面量在对话问句中找不到 → 候选出错的比例(5 路 train 候选;执行结果与 gold 比对判对错)
(c) 细化 / 回指类追问且投影与上一轮 gold 相同 → 本轮 gold 结果是否为上一轮结果的子集
(d) 最高级单数 / how many 类问句 → gold 是否恰好 1 行
train 库无 test-suite 扰动库,正确性口径 = 原库执行结果(行集合 + 列数)与 gold 一致。"""
import json, os, re, sys, io, contextlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor
SRC = 'src/experiments/e109_logic_divergence/logic_divergence.py'
src = open(SRC, encoding='utf-8').read()
assert "sel.args.get('from') or sel.args.get('from_')" in src
head = src[:src.index('# ------------------------------------------------------------------ 部署选择')]
g = {'__name__': 'e109_head', '__file__': SRC}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(head, 'e109_head', 'exec'), g)
import sqlglot
from sqlglot import exp
resolve, flat_and, state = g['resolve'], g['flat_and'], g['state']
HERE = os.path.dirname(os.path.abspath(__file__))

REPLACE = r"\b(what|how) about\b|\binstead\b"
REFINE_CORE = r"\b(of|among|from|within|for) (those|these|them|that one|the above)\b|\bwhich (one )?of (those|these|them)\b"
ALSO = r"\balso\b"; ONLY = r"\b(only|just)\b"
ANAPH = r"\b(it|its|they|them|their|theirs|those|these|ones|he|she|his|her)\b"
NUMW = {'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5', 'six': '6', 'seven': '7', 'eight': '8',
        'nine': '9', 'ten': '10', 'twenty': '20', 'hundred': '100', 'single': '1', 'once': '1', 'twice': '2'}


def cue_class(q):
    q = q.lower()
    if re.search(REPLACE, q): return 'replace'
    if re.search(REFINE_CORE, q): return 'refine'
    if re.search(ALSO, q): return 'also'
    if re.search(ONLY, q): return 'only'
    if re.search(ANAPH, q): return 'anaphor'
    return 'none'


def norm_q(q):
    q = q.lower()
    for w, d in NUMW.items(): q = re.sub(rf'\b{w}\b', f'{w} {d}', q)
    return q


def parse(sql, db):
    try:
        return resolve(sqlglot.parse_one(sql, read='sqlite'), db)
    except Exception:
        return None


def atoms_of(ast):
    out = []
    if ast is None: return out
    for w in ast.find_all(exp.Where):
        for a in flat_and(w.this):
            if a.find(exp.Select) is not None: continue
            cols = [c for c in a.find_all(exp.Column)]
            lits = [l for l in a.find_all(exp.Literal)]
            out.append((a.sql(), cols, lits))
    return out


def run_sql(args):
    key, sql, db = args
    e = executor.run(sql or '', db)
    if e.status != 'ok':
        return key, False, 0, 0, None
    rows = tuple(sorted(map(tuple, e.rows))) if e.n_rows <= 5000 else None
    return key, True, len(e.columns), e.n_rows, rows


from mtsql.data.loader import load_dialogues
D = load_dialogues('sparc', 'train')          # train run 的 dialog_id 是加载器列表下标(已验证 2771/2771 问句一致)
TRUNS = ['e024_train_mining', 'e038a_train_e008a', 'e038b_train_e020', 'e038c_train_e005', 'e031_e014_train']
jobs = []
for di, d in enumerate(D):
    for j, t in enumerate(d['interaction']):
        jobs.append((('gold', di, j), t['query'], d['database_id']))
cand = {}
for rn in TRUNS:
    for l in open(f'src/runs/{rn}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); di, j = int(t['dialog_id']), int(t['turn_id'])
        assert D[di]['interaction'][j]['utterance'].strip() == t['question'].strip()
        cand[(rn, di, j)] = t['pred_sql']
        jobs.append(((rn, di, j), t['pred_sql'], t['db_id']))
print(f'执行 {len(jobs)} 条 SQL(train gold + 5 路候选)…', flush=True)
with ProcessPoolExecutor(max_workers=20) as ex:
    EX = {k: (ok, nc, nr, rows) for k, ok, nc, nr, rows in ex.map(run_sql, jobs, chunksize=64)}

# ---------------- (a) 与候选无关的替换信号 ----------------
DOM = {}
def domain(db, col):
    k = (db, col)
    if k not in DOM:
        tab, c = col.split('.', 1) if '.' in col else ('', col)
        vals = set()
        if tab and c:
            e = executor.run(f'SELECT DISTINCT "{c}" FROM "{tab}" LIMIT 5000', db)
            if e.status == 'ok':
                vals = {str(r[0]).lower().strip() for r in e.rows if r and r[0] is not None}
        DOM[k] = vals
    return DOM[k]


def q_replace(q, prev_ast, db):
    """问句提到了上一轮某个约束列上的另一个库内取值 / 另一个数值。"""
    qn = norm_q(q)
    qnums = set(re.findall(r'\b\d+(?:\.\d+)?\b', qn))
    for s, cols, lits in atoms_of(prev_ast):
        if len(cols) != 1 or len(lits) != 1: continue
        col = f'{cols[0].table}.{cols[0].name}'; v = str(lits[0].this).lower().strip('%').strip()
        if lits[0].is_string:
            for u in domain(db, col):
                if len(u) >= 3 and u != v and re.search(rf'(?<![a-z0-9]){re.escape(u)}(?![a-z0-9])', qn):
                    return True
        else:
            if any(n != v for n in qnums): return True
    return False


inh = defaultdict(Counter)
for di, d in enumerate(D):
    db = d['database_id']
    for j in range(1, len(d['interaction'])):
        pa = parse(d['interaction'][j - 1]['query'], db); ca = parse(d['interaction'][j]['query'], db)
        if pa is None or ca is None: continue
        P = {s for s, _, _ in atoms_of(pa)}; C = {s for s, _, _ in atoms_of(ca)}
        if not P: continue
        kind = 'all' if P <= C else ('none' if not (P & C) else 'partial')
        cc = cue_class(d['interaction'][j]['utterance'])
        inh[(cc, q_replace(d['interaction'][j]['utterance'], pa, db))][kind] += 1

# ---------------- (b) 字面量落地证伪 ----------------
ground = defaultdict(Counter)
base = Counter()
for (rn, di, j), sql in cand.items():
    d = D[di]; db = d['database_id']
    gk = ('gold', di, j)
    okp, ncp, nrp, rp = EX[(rn, di, j)]; okg, ncg, nrg, rg = EX[gk]
    wrong = not (okp and okg and rp is not None and rg is not None and rp == rg and ncp == ncg)
    base[wrong] += 1
    qs = ' || '.join(norm_q(d['interaction'][k]['utterance']) for k in range(j + 1))
    ast = parse(sql, db)
    ung_s = ung_n = False
    for s, cols, lits in atoms_of(ast):
        for l in lits:
            v = str(l.this).lower().strip('%').strip()
            if not v: continue
            if l.is_string:
                if v not in qs: ung_s = True
            else:
                if not re.search(rf'(?<![\d.]){re.escape(v)}(?![\d.])', qs): ung_n = True
    key = '含找不到的字符串' if ung_s else ('含找不到的数值' if ung_n else '字面量全部可落地/无字面量')
    ground[key][wrong] += 1

# ---------------- (c) 包含关系 / (d) 基数 ----------------
SUP = r"\b(most|least|highest|lowest|largest|smallest|oldest|youngest|best|worst|maximum|minimum|longest|shortest|earliest|latest|fewest|greatest|biggest|cheapest|newest)\b"
PLURAL_TOP = r"\btop \d+\b|\btop (two|three|four|five|ten)\b|\b(two|three|four|five|ten) (most|least|highest|lowest)\b"
EACH = r"\b(each|every|per|for all|for different|by (each|their|the))\b"
cont = defaultdict(Counter); card = defaultdict(Counter)
for di, d in enumerate(D):
    db = d['database_id']
    for j, t in enumerate(d['interaction']):
        okg, ncg, nrg, rg = EX[('gold', di, j)]
        ql = t['utterance'].lower()
        if okg:
            if re.search(r'\bhow many\b', ql) and not re.search(EACH, ql):
                card['how many(无 each/per)'][nrg == 1] += 1
            if re.search(SUP, ql) and re.search(r'\b(which|what|who|whose)\b', ql) and not re.search(PLURAL_TOP, ql) \
                    and not re.search(EACH, ql):
                card['最高级单数(无 each/per/top N)'][nrg == 1] += 1
        if j == 0 or not okg or rg is None: continue
        okp, ncp, nrp, rp = EX[('gold', di, j - 1)]
        if not okp or rp is None or nrp == 0: continue
        sp = state(d['interaction'][j - 1]['query'], db); sc = state(t['query'], db)
        if sp is None or sc is None or sp['proj'] != sc['proj']: continue
        cont[cue_class(t['utterance'])][set(rg) <= set(rp)] += 1

# ---------------- 输出 ----------------
def pct(c, k): n = sum(c.values()); return f"{100*c[k]/n:5.1f}%" if n else '  —  '
print('\n' + '=' * 84); print('(a) 追问类别 × 问句替换信号(查库)→ 是否继承上一轮 gold 全部 WHERE 条件'); print('=' * 84)
print(f"{'类别':<9}{'问句提到新取值':<14}{'n':>6}{'全部继承':>9}{'全部丢弃':>9}{'部分':>7}")
for k in sorted(inh):
    c = inh[k]; n = sum(c.values())
    print(f"{k[0]:<11}{str(k[1]):<14}{n:>6}{pct(c,'all'):>9}{pct(c,'none'):>9}{pct(c,'partial'):>7}")

print('\n' + '=' * 84); print('(b) 5 路 train 候选:WHERE 字面量能否在截至本轮的问句中找到 → 候选出错率'); print('=' * 84)
print(f"  整体 n={sum(base.values())},出错率 {100*base[True]/sum(base.values()):.1f}%")
for k in ('含找不到的字符串', '含找不到的数值', '字面量全部可落地/无字面量'):
    c = ground[k]; n = sum(c.values()); print(f"  {k:<22} n={n:<6} 出错率 {pct(c, True)}")

print('\n' + '=' * 84); print('(c) 投影与上一轮 gold 相同时:本轮 gold 结果 ⊆ 上一轮结果 的比例'); print('=' * 84)
for k in sorted(cont):
    c = cont[k]; print(f"  {k:<10} n={sum(c.values()):<5} 子集 {pct(c, True)}")

print('\n' + '=' * 84); print('(d) 基数线索 → gold 恰好 1 行的比例'); print('=' * 84)
for k, c in card.items():
    print(f"  {k:<30} n={sum(c.values()):<5} 恰好 1 行 {pct(c, True)}")

json.dump(dict(inherit=[[list(k), dict(v)] for k, v in inh.items()],
               ground={k: dict(v) for k, v in ground.items()}, base=dict(base),
               containment={k: dict(v) for k, v in cont.items()}, cardinality={k: dict(v) for k, v in card.items()}),
          open(os.path.join(HERE, 'train_calib2.json'), 'w'), ensure_ascii=False, indent=1)
print('\n写出 train_calib2.json')
