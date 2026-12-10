#!/usr/bin/env python3
"""e168 阶段1:pandas 参照解(命令式,与 SQL 候选不共享生成路径)只在门控轮上生成,用执行结果过滤候选簇。
门控(预注册,阵营在 train 上定 θ=0.60):有分歧 且 (票差 ≤1 或 胜出簇覆盖阵营数 ≤2)。
参照解输入:库结构 + 样例行 + 本段对话的**自然语言问句**(不给任何 SQL);输出 pandas 代码,result 为 DataFrame。
裁决(预注册):每簇与参照解比 —— 完全相同(规范化后)= 3;行数相同且列(按取值多重集)一方包含另一方 = 2;否则 0。
  取最高等级 L≥2 的簇集合,集合内按原数票规则选;若无簇 ≥2 或参照解执行失败 → 保持数票。
用法:python ref.py gen <split>   生成(写 refs_<split>.jsonl,可续跑)
      python ref.py eval <split>  评估(需 gold 标签)"""
import json, math, os, re, sqlite3, sys, multiprocessing as mp
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error', 'src/experiments/e168_pandas_ref']
import anatomy as A
from blocs import load, blocs
from transform_probe import run, canon
from mtsql.data.loader import load_dialogues

OUT = 'src/experiments/e168_pandas_ref'
SYS = ("You answer questions about a relational database by writing Python code with pandas. The questions come from "
       "a multi-turn conversation: the CURRENT question may refer to earlier questions (resolve 'those', 'them', 'it', "
       "'their', 'of these' ...) and keeps the conditions of earlier questions that still apply unless it replaces them. "
       "The tables are already loaded as pandas DataFrames in the dict `dfs` (table name -> DataFrame; column names exactly "
       "as in the schema; `pd` is imported). Write Python code that computes the answer from these DataFrames and assigns "
       "it to a variable named `result` as a pandas DataFrame whose columns are exactly the information the question asks "
       "for (one row per answer item; a single number or value as a 1x1 DataFrame). Use pandas operations only -- do not "
       "use SQL or sqlite. Output only the code in one ```python block.")


def db_path(db): return os.path.join(A.DD, 'database', db, db + '.sqlite')


def connect(db):
    c = sqlite3.connect(db_path(db)); c.text_factory = lambda b: b.decode(errors='ignore'); return c


_SCH = {}
def schema_text(db):
    if db in _SCH: return _SCH[db]
    c = connect(db); cur = c.cursor(); out = []
    tabs = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    for t in tabs:
        cols = cur.execute(f'PRAGMA table_info("{t}")').fetchall()
        fks = cur.execute(f'PRAGMA foreign_key_list("{t}")').fetchall()
        pk = [x[1] for x in cols if x[5]]
        s = f"dfs['{t}']: " + ', '.join(f'{x[1]} ({(x[2] or "text").lower()})' for x in cols)
        if pk: s += f'\n  primary key: {", ".join(pk)}'
        for f in fks: s += f'\n  foreign key: {f[3]} -> {f[2]}.{f[4]}'
        try:
            rows = cur.execute(f'SELECT * FROM "{t}" LIMIT 3').fetchall()
            if rows: s += '\n  sample rows: ' + '; '.join(str(tuple(r))[:160] for r in rows)
        except Exception: pass
        out.append(s)
    c.close(); _SCH[db] = '\n'.join(out); return _SCH[db]


def _norm(v):
    try:
        import numpy as _np
        if isinstance(v, _np.generic): v = v.item()
    except Exception: pass
    if v is None: return None
    if isinstance(v, bool): return int(v)
    if isinstance(v, float):
        if math.isnan(v): return None
        return int(v) if v.is_integer() else round(v, 4)
    if isinstance(v, (bytes, bytearray)): return v.decode(errors='ignore')
    if isinstance(v, str):
        s = v.strip()
        try:
            f = float(s)
            if s.lower() not in ('nan', 'inf', '-inf', 'infinity'):
                return int(f) if f.is_integer() else round(f, 4)
        except ValueError: pass
        return s
    return v


def norm_rows(rows):
    return None if rows is None else [tuple(_norm(x) for x in r) for r in rows]


PYX = '/home/fxy/software/miniconda3/envs/tableQA/bin/python'     # 带 pandas 的独立解释器(主环境无 pandas)


def exec_ref(a):
    import subprocess
    code, db = a
    if not code or re.search(r'sqlite|read_sql|\.execute\(', code): return a, ('rejected', None)
    try:
        p = subprocess.run([PYX, f'{OUT}/pd_runner.py', db_path(db)], input=code, capture_output=True, text=True, timeout=30)
        o = json.loads(p.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired: return a, ('timeout', None)
    except Exception: return a, ('crash', None)
    return a, (o['status'], norm_rows([tuple(r) for r in o['rows']]) if o['status'] == 'ok' else None)


def extract_code(text):
    m = re.findall(r'```(?:python)?\s*\n(.*?)```', text or '', re.S)
    return (m[-1] if m else (text or '')).strip()


def questions(split):
    if split == 'train':
        mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json'))
        D = load_dialogues('sparc', 'train')
        return lambda k: [t['utterance'] for t in D[mids[int(k[0])]]['interaction'][:k[1] + 1]]
    D = load_dialogues('sparc', 'dev')
    return lambda k: [t['utterance'] for t in D[int(k[0])]['interaction'][:k[1] + 1]]


_BLOC = None
def bloc_map():
    global _BLOC
    if _BLOC is None:
        k, _, S, _ = load('train'); _, grp, _ = blocs(k, S, 0.60)
        _BLOC = {n: i for i, g in enumerate(grp) for n in g}
    return _BLOC


def fired(keys, SIG):
    bm = bloc_map(); F = {}
    for k in keys:
        g = defaultdict(list)
        for n in A.NM:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        if len(g) < 2: continue
        best = max(g, key=lambda s: (len(g[s]), -min(A.NM.index(n) for n in g[s])))
        cnt = sorted((len(v) for v in g.values()), reverse=True)
        gap = cnt[0] - cnt[1]; ind = len({bm[n] for n in g[best]})
        if gap <= 1: F[k] = '可翻盘带'
        elif ind <= 2: F[k] = '票差大·低独立'
    return F


def gen(split):
    from mtsql.llm.client import LLMClient
    keys, OK, SIG, FORM = load(split)
    _, META, _, _ = A.load(split)
    F = fired(keys, SIG); Qs = questions(split)
    path = f'{OUT}/refs_{split}.jsonl'
    done = {tuple(json.loads(l)['key']) for l in open(path)} if os.path.exists(path) else set()
    todo = [k for k in keys if k in F and k not in done]
    print(f'{split}:门控开火 {len(F)} 轮(' + ' / '.join(f'{a} {b}' for a, b in Counter(F.values()).items()) + f');待生成 {len(todo)}', flush=True)
    llm = LLMClient('Qwen3-8B', 'http://localhost:8017/v1', 'DUMMY', think=True)
    def one(k):
        qs = Qs(k); db = META[k]['db']
        conv = '\n'.join(f'Q{i + 1}: {q}' for i, q in enumerate(qs[:-1])) or '(none - this is the first question)'
        user = f'Tables:\n{schema_text(db)}\n\nEarlier questions:\n{conv}\n\nCurrent question: {qs[-1]}'
        try: resp = llm.chat([{'role': 'system', 'content': SYS}, {'role': 'user', 'content': user}], max_tokens=4000, think=True)
        except Exception as e: resp = ''
        resp = re.sub(r'(?s)<think>.*?</think>', '', resp or '').strip()
        return k, resp
    with open(path, 'a', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=16) as ex:
        for i, (k, resp) in enumerate(ex.map(one, todo)):
            f.write(json.dumps(dict(key=list(k), gate=F[k], db=META[k]['db'], resp=resp, code=extract_code(resp)), ensure_ascii=False) + '\n'); f.flush()
            if i % 25 == 0: print(f'  {i + 1}/{len(todo)}', flush=True)
    print('生成完成', flush=True)


def colsets(rows):
    return Counter(tuple(sorted(map(repr, c))) for c in zip(*rows)) if rows else Counter()


def level(ref, cand):
    if ref is None or cand is None: return 0
    if canon(ref) == canon(cand): return 3
    if len(ref) == len(cand) and len(ref) > 0:
        a, b = colsets(ref), colsets(cand)
        if not (a - b) or not (b - a): return 2
    return 0


def evaluate(split):
    keys, OK, SIG, FORM = load(split)
    _, META, SQL, _ = A.load(split)
    R = {tuple(json.loads(l)['key']): json.loads(l) for l in open(f'{OUT}/refs_{split}.jsonl', encoding='utf-8')}
    R = {(str(k[0]), int(k[1])): v for k, v in R.items()}
    with ProcessPoolExecutor(max_workers=16) as ex: EX = dict(ex.map(exec_ref, sorted({(v['code'], v['db']) for v in R.values()}), chunksize=4))
    jobs = sorted({(SQL[(n, k)], META[k]['db']) for k in R for n in A.NM} | {(META[k]['gold'], META[k]['db']) for k in R})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=16))
    st = Counter(EX[(v['code'], v['db'])][0] for v in R.values())
    print(f'\n######## {split}:参照解 {len(R)} 轮;执行状态 ' + ' / '.join(f'{a} {b}' for a, b in st.most_common()))
    res = defaultdict(Counter); rows_out = []
    for k, v in R.items():
        db = META[k]['db']; status, ref = EX[(v['code'], db)]
        g = defaultdict(list)
        for n in A.NM:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        best = max(g, key=lambda s: (len(g[s]), -min(A.NM.index(n) for n in g[s])))
        rep = lambda s: max(g[s], key=lambda n: (FORM[(n, k)], -A.NM.index(n)))
        base_ok = OK[(rep(best), k)]
        gold = norm_rows(RAW[(META[k]['gold'], db)])
        ref_ok = status == 'ok' and gold is not None and canon(ref) == canon(gold)
        lv = {s: level(ref if status == 'ok' else None, norm_rows(RAW[(SQL[(g[s][0], k)], db)])) for s in g}
        L = max(lv.values())
        if L >= 2:
            surv = [s for s in g if lv[s] == L]
            pick = max(surv, key=lambda s: (len(g[s]), -min(A.NM.index(n) for n in g[s])))
        else: pick = best
        new_ok = OK[(rep(pick), k)]
        c = res[v['gate']]
        c['n'] += 1; c['ref_ok'] += ref_ok; c['base'] += base_ok; c['new'] += new_ok
        c['abstain'] += L < 2; c['match3'] += L == 3; c['match2'] += L == 2
        c['change'] += pick != best; c['win'] += new_ok and not base_ok; c['loss'] += base_ok and not new_ok
        c['change_right'] += pick != best and new_ok; c['change_wrong'] += pick != best and not new_ok
        rows_out.append(dict(key=list(k), gate=v['gate'], status=status, ref_ok=ref_ok, L=L, change=pick != best, base_ok=base_ok, new_ok=new_ok))
    for gname, c in res.items():
        print(f'  [{gname}] {c["n"]} 轮:参照解自身答对 {c["ref_ok"]}({100*c["ref_ok"]/c["n"]:.0f}%);'
              f'完全匹配某簇 {c["match3"]} / 仅投影级匹配 {c["match2"]} / 弃权 {c["abstain"]}')
        print(f'      数票对 {c["base"]} → 裁决后 {c["new"]}(赢 {c["win"]} / 输 {c["loss"]});改判 {c["change"]} 次,改判后对 {c["change_right"]} / 错 {c["change_wrong"]}')
    W = sum(c['win'] for c in res.values()); Lo = sum(c['loss'] for c in res.values())
    print(f'  合计:赢 {W} / 输 {Lo},净 {W - Lo} 轮 = {100*(W - Lo)/len(keys):+.2f}pp(简化数票口径)')
    json.dump(rows_out, open(f'{OUT}/eval_{split}.json', 'w'), ensure_ascii=False)


if __name__ == '__main__':
    {'gen': gen, 'eval': evaluate}[sys.argv[1]](sys.argv[2])
