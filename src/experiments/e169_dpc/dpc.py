#!/usr/bin/env python3
"""e169:DPC 完整版(区分库 + 可见数据上的 pandas 求解器 + BS-F1),跨簇对决 X 与簇内对决 W。规则见 PREREG.md。
用法:python dpc.py build <split>   构造对决与区分库(零 GPU,写 duels_<split>.json)
      python dpc.py solve <split>   求解器生成(GPU,写 solve_<split>.jsonl,可续跑)
      python dpc.py eval  <split>   判胜与评估"""
import json, os, random, re, sqlite3, subprocess, sys, tempfile
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error',
                'src/experiments/e168_pandas_ref', 'src/experiments/e148_lowvote_judge']
import anatomy as A
from blocs import load
import ref as RF
from gates import skel
import kway as K
from scipy.optimize import linear_sum_assignment

OUT = 'src/experiments/e169_dpc'
TMP = os.environ.get('E169_TMP', '/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e169')
SOLVER_SYS = (
    "You answer the LAST question of a conversation with a database. You are given the COMPLETE content of a tiny "
    "database: every row of every relevant table. The earlier questions give context: the last question may refer to "
    "them ('those', 'them', 'it', 'their', 'of these' ...) and keeps their conditions that still apply unless it "
    "replaces them. The tables are loaded as pandas DataFrames in the dict `dfs` (table name -> DataFrame; column "
    "names exactly as shown; `pd` is imported). Write Python code that computes the answer to the LAST question on "
    "this data and assigns it to `result` as a pandas DataFrame whose columns are exactly the information the "
    "question asks for (one row per answer item; a single number or value as a 1x1 DataFrame). Use pandas operations "
    "only -- no SQL. Output only the code in one ```python block.")


# ---------------------------------------------------------------- 对决
def duels(split):
    keys, OK, SIG, FORM = load(split)
    _, META, SQL, _ = A.load(split)
    bm = RF.bloc_map(); D = []
    for k in keys:
        g = defaultdict(list)
        for n in A.NM:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        if not g: continue
        order = sorted(g, key=lambda s: (-len(g[s]), min(A.NM.index(n) for n in g[s])))
        rep = lambda s: max(g[s], key=lambda n: (FORM[(n, k)], -A.NM.index(n)))
        best = order[0]; a = rep(best)
        if len(order) >= 2:
            gap = len(g[order[0]]) - len(g[order[1]]); ind = len({bm[n] for n in g[best]})
            if gap <= 1 or ind <= 2:
                D.append(dict(key=list(k), kind='X', gate='可翻盘带' if gap <= 1 else '票差大·低独立', db=META[k]['db'],
                              a=a, b=rep(order[1]), sa=SQL[(a, k)], sb=SQL[(rep(order[1]), k)], gold=META[k]['gold']))
                continue
        sk = defaultdict(list)
        for n in g[best]: sk[skel(SQL[(n, k)])].append(n)
        if len(sk) >= 2:
            ska = skel(SQL[(a, k)])
            others = [s for s in sk if s != ska]
            sb = max(others, key=lambda s: (len(sk[s]), max(FORM[(n, k)] for n in sk[s])))
            b = max(sk[sb], key=lambda n: (FORM[(n, k)], -A.NM.index(n)))
            D.append(dict(key=list(k), kind='W', gate='全票一致' if len(order) == 1 else '被信任区', db=META[k]['db'],
                          a=a, b=b, sa=SQL[(a, k)], sb=SQL[(b, k)], gold=META[k]['gold']))
    return D


def full_rows(con, sql):
    try:
        cur = con.execute(sql)
        return [tuple(r) for r in cur.fetchall()[:500]]
    except Exception: return None


def build_one(d):
    t = hash(tuple(d['key'])) % 100000
    sqls = [d['sa'], d['sb']]
    try: data = K.fetch_seed(d['db'], K.tables_of(sqls), seed=t)
    except Exception: return dict(d, ok=False, why='种子读取失败')
    if not data: return dict(d, ok=False, why='无表')
    rng = random.Random(t); best = None
    def sigs_of(choose):
        con = K.build_db(data, choose); s = [K.exec_on(con, q) for q in sqls]; con.close(); return s
    for trial in range(150):
        m = rng.choice([2, 3, 5, 8, 15])
        choose = {tn: [list(x) for x in rng.sample(rows, min(m, len(rows)))] for tn, (cols, rows) in data.items()}
        tabs = [tn for tn in choose if choose[tn]]
        if trial % 3 == 1 and tabs:
            tn = rng.choice(tabs); choose[tn].append(list(rng.choice(choose[tn])))
        if K.n_distinct(sigs_of(choose)) >= 2: best = choose; break
    if best is None: return dict(d, ok=False, why='未区分')
    choose = best; changed = True
    while changed:
        changed = False
        for tn in list(choose):
            for i in range(len(choose[tn])):
                cand = dict(choose); cand[tn] = choose[tn][:i] + choose[tn][i + 1:]
                if K.n_distinct(sigs_of(cand)) >= 2: choose = cand; changed = True; break
            if changed: break
    con = K.build_db(data, choose)
    ra, rb = full_rows(con, d['sa']), full_rows(con, d['sb'])
    gtabs = K.tables_of([d['gold']]); have = {x.lower() for x in data}
    rg = full_rows(con, d['gold']) if gtabs <= have else None
    con.close()
    inst = {tn: ([c for c, _ in data[tn][0]], [['NULL' if v is None else v for v in r] for r in rows]) for tn, rows in choose.items()}
    n = lambda r: None if r is None else RF.norm_rows(r)
    return dict(d, ok=True, inst=inst, schema={tn: data[tn][0] for tn in choose}, ra=n(ra), rb=n(rb), rg=n(rg),
                nrows=sum(len(v) for v in choose.values()))


def build(split):
    D = duels(split)
    print(f'{split}:对决 {len(D)}(' + ' / '.join(f'{a}{b} {c}' for (a, b), c in Counter((x["kind"], x["gate"]) for x in D).items()) + ')', flush=True)
    with ProcessPoolExecutor(max_workers=20) as ex: B = list(ex.map(build_one, D, chunksize=4))
    print('  区分库:' + ' / '.join(f'{a} {b}' for a, b in Counter('成功' if x['ok'] else x['why'] for x in B).items()), flush=True)
    json.dump(B, open(f'{OUT}/duels_{split}.json', 'w'), ensure_ascii=False, default=str)


# ---------------------------------------------------------------- 求解器
def inst_text(x):
    out = []
    for tn, (cols, rows) in x['inst'].items():
        out.append(f"dfs['{tn}'] ({len(rows)} rows)\n" + K.table_text(cols, [[str(v) for v in r] for r in rows], cell=80))
    return '\n\n'.join(out)


def solve(split):
    from mtsql.llm.client import LLMClient
    B = [x for x in json.load(open(f'{OUT}/duels_{split}.json')) if x['ok']]
    Qs = RF.questions(split)
    path = f'{OUT}/solve_{split}.jsonl'
    done = {(tuple(json.loads(l)['key']), json.loads(l)['kind']) for l in open(path)} if os.path.exists(path) else set()
    todo = [x for x in B if (tuple(x['key']), x['kind']) not in done]
    print(f'{split}:待求解 {len(todo)} / {len(B)}', flush=True)
    llm = LLMClient('Qwen3-8B', 'http://localhost:8017/v1', 'DUMMY', think=True)
    def one(x):
        qs = Qs(tuple(x['key']))
        conv = '\n'.join(f'Q{i + 1}: {q}' for i, q in enumerate(qs[:-1])) or '(none - this is the first question)'
        user = f'Tiny database (complete content):\n{inst_text(x)}\n\nEarlier questions:\n{conv}\n\nLast question: {qs[-1]}'
        try: resp = llm.chat([{'role': 'system', 'content': SOLVER_SYS}, {'role': 'user', 'content': user}], max_tokens=6000, think=True)
        except Exception: resp = ''
        return x, re.sub(r'(?s)<think>.*?</think>', '', resp or '').strip()
    with open(path, 'a', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=16) as ex:
        for i, (x, resp) in enumerate(ex.map(one, todo)):
            f.write(json.dumps(dict(key=x['key'], kind=x['kind'], resp=resp, code=RF.extract_code(resp)), ensure_ascii=False) + '\n'); f.flush()
            if i % 25 == 0: print(f'  {i + 1}/{len(todo)}', flush=True)
    print('求解完成', flush=True)


# ---------------------------------------------------------------- 判胜
def bsf1(P, R):
    if P is None or R is None: return -1.0
    if not P and not R: return 1.0
    if not P or not R: return 0.0
    S = np.zeros((len(P), len(R)))
    cp = [Counter(map(repr, p)) for p in P]; cr = [Counter(map(repr, r)) for r in R]
    for i, a in enumerate(cp):
        la = sum(a.values())
        for j, b in enumerate(cr):
            ov = sum((a & b).values())
            if ov: pr, rc = ov / la, ov / sum(b.values()); S[i, j] = 2 * pr * rc / (pr + rc)
    ri, ci = linear_sum_assignment(-S); m = S[ri, ci].sum()
    p, r = m / len(P), m / len(R)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def run_solver(a):
    code, inst_json = a
    if not code or re.search(r'sqlite|read_sql|\.execute\(', code): return a, ('rejected', None)
    inst = json.loads(inst_json)
    os.makedirs(TMP, exist_ok=True)
    fd, path = tempfile.mkstemp(suffix='.sqlite', dir=TMP); os.close(fd)
    try:
        con = sqlite3.connect(path)
        for tn, (cols, rows) in inst.items():
            con.execute(f'CREATE TABLE "{tn}" (' + ', '.join('"' + c.replace('"', '""') + '"' for c in cols) + ')')
            con.executemany(f'INSERT INTO "{tn}" VALUES (' + ','.join('?' * len(cols)) + ')',
                            [[None if v == 'NULL' else v for v in r] for r in rows])
        con.commit(); con.close()
        p = subprocess.run([RF.PYX, 'src/experiments/e168_pandas_ref/pd_runner.py', path], input=code, capture_output=True, text=True, timeout=30)
        o = json.loads(p.stdout.strip().splitlines()[-1])
        return a, (o['status'], RF.norm_rows([tuple(r) for r in o['rows']]) if o['status'] == 'ok' else None)
    except subprocess.TimeoutExpired: return a, ('timeout', None)
    except Exception: return a, ('crash', None)
    finally:
        try: os.remove(path)
        except OSError: pass


def evaluate(split):
    keys, OK, SIG, FORM = load(split)
    B = {(tuple(x['key']), x['kind']): x for x in json.load(open(f'{OUT}/duels_{split}.json')) if x['ok']}
    S = {(tuple(json.loads(l)['key']), json.loads(l)['kind']): json.loads(l) for l in open(f'{OUT}/solve_{split}.jsonl', encoding='utf-8')}
    jobs = sorted({(S[i]['code'], json.dumps(B[i]['inst'], default=str)) for i in S if i in B})
    with ProcessPoolExecutor(max_workers=16) as ex: EX = dict(ex.map(run_solver, jobs, chunksize=2))
    C = defaultdict(Counter); rows = []
    for i, s in S.items():
        if i not in B: continue
        x = B[i]; k = (str(x['key'][0]), int(x['key'][1]))
        st, ref = EX[(s['code'], json.dumps(x['inst'], default=str))]
        fa, fb = (bsf1(x['ra'], ref), bsf1(x['rb'], ref)) if st == 'ok' else (-1, -1)
        sw = st == 'ok' and fb > fa
        if x['kind'] == 'X' or split == 'dev':
            la, lb = OK[(x['a'], k)], OK[(x['b'], k)]
        else:
            if x['rg'] is None: la = lb = None
            else:
                from transform_probe import canon
                la, lb = canon(x['ra']) == canon(x['rg']), canon(x['rb']) == canon(x['rg'])
        form = '一侧空·另一侧≤2行' if (not x['ra'] and x['rb'] and len(x['rb']) <= 2) or (not x['rb'] and x['ra'] and len(x['ra']) <= 2) else '其他形态'
        ref_right = None if la is None else (st == 'ok' and ((la and fa > fb) or (lb and fb > fa)))
        for tag in (f'{x["kind"]}·{x["gate"]}', f'{x["kind"]}·{form}', '合计'):
            c = C[tag]; c['n'] += 1; c['ok_exec'] += st == 'ok'
            if la is None: c['未知'] += 1; continue
            c['差异轮'] += la != lb
            c['改判'] += sw; c['改判对'] += sw and lb; c['改判错'] += sw and la and not lb
            c['赢'] += sw and lb and not la; c['输'] += sw and la and not lb
            if la != lb and st == 'ok' and fa != fb: c['判对'] += (fb > fa) == lb; c['可判'] += 1
        rows.append(dict(key=x['key'], kind=x['kind'], gate=x['gate'], status=st, fa=fa, fb=fb, switch=sw, la=la, lb=lb, form=form))
    print(f'\n######## {split}')
    for tag, c in sorted(C.items()):
        acc = f'{100*c["判对"]/c["可判"]:.0f}%' if c['可判'] else '—'
        print(f'  {tag:<26} 对决 {c["n"]:>4} 可执行 {c["ok_exec"]:>4} 未知 {c["未知"]:>3} | A/B 对错不同 {c["差异轮"]:>3},'
              f'其中求解器能分 {c["可判"]:>3} 判准 {acc:>4} | 改判 {c["改判"]:>3}(对 {c["改判对"]} / 改坏 {c["改判错"]}) 赢 {c["赢"]} 输 {c["输"]}')
    json.dump(rows, open(f'{OUT}/eval_{split}.json', 'w'), ensure_ascii=False, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o))


if __name__ == '__main__':
    {'build': build, 'solve': solve, 'eval': evaluate}[sys.argv[1]](sys.argv[2])
