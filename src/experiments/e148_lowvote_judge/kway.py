#!/usr/bin/env python3
"""e148-3:dev 低票层(票占比 ≤0.45)的 k 选一判官。单 Qwen3-8B(协议内),确定性引擎。

阶段 build:对每个入选轮,构造一个"区分实例"——一个小到可以整表喂给模型的子库,
           要求各簇代表在其上给出**内容互不相同**的结果(尽量 k 个都不同,退化时保留尽可能多)。
阶段 judge:把历史问句 + 当前问句 + 小库全部内容 + 各簇答案表交给 8B,让它选一个。
           两种呈现顺序(原序 / 逆序)各判一次,两序一致才采纳,否则弃权(按保持顶团计)。
gold 只用于事后打分,不进入任何提示。
"""
import argparse, json, os, random, re, sqlite3, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths, dataset_dir; bootstrap_paths()
import ev as E
HERE = os.path.dirname(os.path.abspath(__file__))
DD = dataset_dir('sparc')
ORIG = lambda db: os.path.join(DD, 'database', db, db + '.sqlite')
ROUTES = {'e055首轮池': 'e139_e055fp', '两步规划': 'e139_plan2', '编辑式': 'e139_edit', 'e057首轮池': 'e138a_full_hist',
          'e005': 'e139_e005', 'e007': 'e139_e007', '链式改写v2': 'e142_chainrw_bankv2', '编辑词表': 'e137_bi_compedit'}
NM = list(ROUTES)
SHARE_MAX = 0.45
MODEL, BASE_URL = 'Qwen3-8B', 'http://127.0.0.1:8017/v1'

# ---------------------------------------------------------------- 池与分簇
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, (None, None)
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, (((rows, len(cols)) if rows else ((), cols)), cols)

def load_pool():
    CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
    R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
    SQL = {(n, t): (CH[ROUTES[n]]['sql'].get(str(t), '') or '') for n in NM for t in range(len(R))}
    META = {t: dict(db=R[t]['db_id'], gold=R[t]['gold'], q=R[t]['question'],
                    dlg=str(R[t]['dialog_id']), turn=int(R[t]['turn_id'])) for t in range(len(R))}
    jobs = sorted({(SQL[(n, t)], META[t]['db']) for n in NM for t in META} | {(META[t]['gold'], META[t]['db']) for t in META})
    with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, jobs, chunksize=64))
    return SQL, META, EXE

def cluster(SQL, META, EXE):
    sig = lambda n, t: EXE[(SQL[(n, t)], META[t]['db'])][0]
    col = lambda n, t: EXE[(SQL[(n, t)], META[t]['db'])][1]
    def rep(t, mem):
        if len(mem) >= 2:
            lv = [n for n in mem if col(n, t) is not None]
            if len(lv) >= 2:
                c = Counter(col(n, t) for n in lv).most_common(1)[0][0]; lv = [n for n in lv if col(n, t) == c]
            else: lv = mem
            return max(lv, key=lambda n: (float(E.SIGN @ E.form(SQL[(n, t)])), -NM.index(n)))
        return mem[0]
    out = {}
    for t in META:
        g = defaultdict(list)
        for n in NM:
            if sig(n, t) is not None: g[sig(n, t)].append(n)
        if not g: continue
        order = sorted(g, key=lambda s: (-len(g[s]), min(NM.index(n) for n in g[s])))
        nex = sum(len(v) for v in g.values())
        out[t] = dict(reps=[rep(t, g[s]) for s in order], votes=[len(g[s]) for s in order],
                      share=len(g[order[0]]) / nex, nex=nex)
    return out, sig

# ---------------------------------------------------------------- 区分实例(k 路)
def tables_of(sqls):
    s = ' '.join(sqls).lower()
    return set(re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)', s))

def fetch_seed(db, names, cap=200, seed=0):
    con = sqlite3.connect(f'file:{ORIG(db)}?mode=ro', uri=True)
    con.text_factory = lambda b: b.decode(errors='ignore')
    real = {r[0].lower(): r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    rng = random.Random(seed); data = {}
    for n in sorted(names):
        if n not in real: continue
        tn = real[n]
        cols = [(r[1], r[2] or '') for r in con.execute(f'PRAGMA table_info("{tn}")')]
        cnt = con.execute(f'SELECT COUNT(*) FROM "{tn}"').fetchone()[0]
        if cnt <= cap: rows = con.execute(f'SELECT * FROM "{tn}"').fetchall()
        else:
            lo, hi = con.execute(f'SELECT MIN(rowid), MAX(rowid) FROM "{tn}"').fetchone()
            ids = sorted(rng.sample(range(lo, hi + 1), min(cap * 2, hi - lo + 1)))
            rows = con.execute(f'SELECT * FROM "{tn}" WHERE rowid IN ({",".join(map(str,ids))})').fetchall()[:cap]
        data[tn] = (cols, [list(r) for r in rows])
    con.close(); return data

def build_db(data, choose):
    con = sqlite3.connect(':memory:')
    for tn, (cols, _) in data.items():
        con.execute(f'CREATE TABLE "{tn}" (' + ', '.join('"' + c.replace('"', '""') + '" ' + ty for c, ty in cols) + ')')
        if choose.get(tn):
            con.executemany(f'INSERT INTO "{tn}" VALUES (' + ','.join('?' * len(cols)) + ')', choose[tn])
    return con

def exec_on(con, sql):
    try:
        t0 = time.time(); con.set_progress_handler(lambda: 1 if time.time() - t0 > 2 else 0, 5000)
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = [tuple('' if v is None else str(v) for v in r) for r in cur.fetchall()]
        return (len(cols), len(rows), hash(tuple(sorted(rows))))
    except Exception: return None

def rows_on(con, sql, cap=12):
    try:
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description] if cur.description else []
        return cols, [['NULL' if v is None else str(v) for v in r] for r in cur.fetchmany(cap)]
    except Exception: return [], []

def n_distinct(sigs):
    """内容互异的组数:None 视为各自独立失败,全空的不算区分。"""
    good = [s for s in sigs if s is not None]
    if not good or max(s[1] for s in good) == 0: return 0
    return len({(s[0], s[2]) if s[0] else (s[0], s[1]) for s in good})

def distinguish(task):
    t, sqls, db, gold = task['t'], task['sqls'], task['db'], task['gold']
    k = len(sqls)
    try: data = fetch_seed(db, tables_of(sqls + [gold]), seed=t)
    except Exception: return dict(t=t, ok=False, why='种子读取失败')
    if not data: return dict(t=t, ok=False, why='无表')
    rng = random.Random(t); best = None
    def sigs_of(choose):
        con = build_db(data, choose); s = [exec_on(con, q) for q in sqls]; con.close(); return s
    for trial in range(120):
        m = rng.choice([2, 3, 5, 8, 15])
        choose = {tn: [list(x) for x in rng.sample(rows, min(m, len(rows)))] for tn, (cols, rows) in data.items()}
        tabs = [tn for tn in choose if choose[tn]]
        if trial % 3 == 1 and tabs:
            tn = rng.choice(tabs); choose[tn].append(list(rng.choice(choose[tn])))
        nd = n_distinct(sigs_of(choose))
        if nd < 2: continue
        if best is None or nd > best[0]: best = (nd, choose)
        if nd == k: break
    if best is None: return dict(t=t, ok=False, why='120 次未区分')
    nd, choose = best
    changed = True                                                    # 贪心删行至最小,保持区分度不降
    while changed:
        changed = False
        for tn in list(choose):
            for i in range(len(choose[tn])):
                cand = dict(choose); cand[tn] = choose[tn][:i] + choose[tn][i + 1:]
                if n_distinct(sigs_of(cand)) >= nd:
                    choose = cand; changed = True; break
            if changed: break
    con = build_db(data, choose)
    views = [rows_on(con, q) for q in sqls]
    sg = exec_on(con, gold); ss = [exec_on(con, q) for q in sqls]
    con.close()
    inst = {tn: ([c for c, _ in data[tn][0]], [['NULL' if v is None else str(v) for v in r] for r in rows])
            for tn, rows in choose.items()}
    return dict(t=t, ok=True, n_distinct=nd, k=k, rows=sum(len(v) for v in choose.values()), inst=inst,
                views=views, eq_gold=[sg is not None and s is not None and s == sg for s in ss])

# ---------------------------------------------------------------- 判官
SYS = ("You check which of several answers is correct for the LAST question of a conversation with a database. "
       "You are given the COMPLETE content of a tiny database (every row of every relevant table) and the candidate "
       "answers as result tables. No SQL is given: work it out from the data yourself. First state precisely what the "
       "LAST question asks for, taking the earlier questions into account (which earlier conditions still apply, what "
       "is listed or counted, which attributes are shown). Then go through the rows of the tiny database and decide "
       "which rows and values belong in the correct answer. Then compare with each candidate answer. Judge by content "
       "(which rows, which values, how many, which attributes), not by how columns are named. Do not prefer an answer "
       "for being shorter, longer, or listed first. End with a final line exactly 'VERDICT: <letter>'.")
LET = 'ABCDEFGH'
def table_text(cols, rows, cell=60):
    head = ' | '.join(map(str, cols))
    return head + ('\n(no rows)' if not rows else '\n' + '\n'.join(' | '.join(str(v)[:cell] for v in r) for r in rows))
def messages(rec, order):
    hist = ''.join(f'{i+1}. {q}\n' for i, q in enumerate(rec['history']))
    db = '\n\n'.join(f'Table {tn}:\n{table_text(c, r)}' for tn, (c, r) in rec['inst'].items())
    ans = '\n\n'.join(f'Answer {LET[i]}:\n{table_text(*rec["views"][j])}' for i, j in enumerate(order))
    user = ((f'Earlier questions in this conversation:\n{hist}\n' if hist else '')
            + f'LAST question: {rec["question"]}\n\nTiny database (complete content):\n{db}\n\n{ans}\n\n'
            f'Which answer is correct for the LAST question on this tiny database?')
    return [{'role': 'system', 'content': SYS}, {'role': 'user', 'content': user}]
def parse(txt, k):
    t = re.sub(r'(?s)<think>.*?</think>', ' ', txt or '')
    m = re.findall(r'VERDICT:\s*\**\s*([A-H])\b', t, re.I)
    return m[-1].upper() if m and LET.index(m[-1].upper()) < k else ''

# ---------------------------------------------------------------- 驱动
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['build', 'judge', 'score'], required=True)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--mode', choices=['k', '2'], default='k', help="k=全部簇 k 选一;2=只给顶团与次团(二选一对照)")
    a = ap.parse_args()
    SQL, META, EXE = load_pool(); CL, sig = cluster(SQL, META, EXE)
    gs = {t: EXE[(META[t]['gold'], META[t]['db'])][0] for t in META}
    ok = lambda n, t: sig(n, t) is not None and sig(n, t) == gs[t]
    band = [t for t in sorted(CL) if CL[t]['share'] <= SHARE_MAX]
    HIST = defaultdict(list)
    for t in sorted(META, key=lambda x: (META[x]['dlg'], META[x]['turn'])): HIST[META[t]['dlg']].append(t)
    INST_F = os.path.join(HERE, 'kway_inst.jsonl')
    REC_F = os.path.join(HERE, f'kway_judge{"" if a.mode == "k" else "_top2"}.jsonl')

    if a.stage == 'build':
        print(f'低票层 {len(band)} 轮(全 dev {len(CL)});簇数分布 '
              f'{dict(sorted(Counter(len(CL[t]["reps"]) for t in band).items()))}')
        tasks = [dict(t=t, db=META[t]['db'], gold=META[t]['gold'],
                      sqls=[SQL[(n, t)] for n in CL[t]['reps']]) for t in band]
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            res = list(ex.map(distinguish, tasks, chunksize=1))
        with open(INST_F, 'w', encoding='utf-8') as f:
            for r in res:
                if not r['ok']: continue
                t = r['t']; prev = [x for x in HIST[META[t]['dlg']] if META[x]['turn'] < META[t]['turn']]
                r.update(history=[META[x]['q'] for x in prev], question=META[t]['q'],
                         routes=CL[t]['reps'], votes=CL[t]['votes'])
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        good = [r for r in res if r['ok']]
        print(f'建成区分实例 {len(good)}/{len(band)};k 个簇全部区分开 '
              f'{sum(r["n_distinct"] == r["k"] for r in good)};实例中位行数 '
              f'{sorted(r["rows"] for r in good)[len(good)//2] if good else 0};'
              f'正解落在实例上可辨(有簇与 gold 一致) {sum(any(r["eq_gold"]) for r in good)}')
        for r in res:
            if not r['ok']: print('  未建成:', r['t'], r['why'])

    elif a.stage == 'judge':
        from mtsql.llm.client import LLMClient
        recs = [json.loads(l) for l in open(INST_F, encoding='utf-8')]
        if a.mode == '2':
            recs = [r for r in recs if len(r['views']) >= 2]
            for r in recs: r['views'] = r['views'][:2]   # 只保留顶团与次团
        llm = LLMClient(model=MODEL, base_url=BASE_URL, api_key='EMPTY', think=True)
        lock = __import__('threading').Lock(); done = [0]
        def work(rec):
            k = len(rec['views']); out = []
            for order in (list(range(k)), list(range(k))[::-1]):
                v, txt = '', ''
                for _ in range(2):
                    try:
                        txt = llm.chat(messages(rec, order), max_tokens=8000)
                        v = parse(txt, k)
                        if v: break
                    except Exception: pass
                out.append(order[LET.index(v)] if v else None)
            with lock:
                done[0] += 1
                if done[0] % 10 == 0: print(f'  已判 {done[0]}/{len(recs)}', flush=True)
            return dict(t=rec['t'], picks=out, choice=(out[0] if out[0] is not None and out[0] == out[1] else None))
        with ThreadPoolExecutor(max_workers=a.workers) as ex: res = list(ex.map(work, recs))
        with open(REC_F, 'w', encoding='utf-8') as f:
            for r in res: f.write(json.dumps(r, ensure_ascii=False) + '\n')
        print(f'判完 {len(res)};两序一致 {sum(r["choice"] is not None for r in res)}'
              f'({100*sum(r["choice"] is not None for r in res)/max(len(res),1):.0f}%)')

    else:
        recs = {json.loads(l)['t']: json.loads(l) for l in open(INST_F, encoding='utf-8')}
        J = {json.loads(l)['t']: json.loads(l) for l in open(REC_F, encoding='utf-8')}
        N = len(CL)
        base = sum(ok(CL[t]['reps'][0], t) for t in band)
        after = fired = right = 0
        for t in band:
            c = J.get(t, {}).get('choice') if t in recs else None
            n = CL[t]['reps'][c] if c is not None else CL[t]['reps'][0]
            if c is not None and c != 0: fired += 1
            after += ok(n, t); right += ok(n, t) and c not in (None, 0)
        top2 = sum(ok(CL[t]['reps'][0], t) or (len(CL[t]['reps']) > 1 and ok(CL[t]['reps'][1], t)) for t in band)
        orc = sum(any(ok(n, t) for n in NM) for t in band)
        print(f'低票层 {len(band)} 轮(占全 dev {100*len(band)/N:.1f}%)')
        print(f'  数票基线 {base}({100*base/len(band):.1f}%) → 判官后 {after}({100*after/len(band):.1f}%)  '
              f'Δ层内 {100*(after-base)/len(band):+.1f}pp  Δ全 dev {100*(after-base)/N:+.2f}pp')
        print(f'  改判 {fired} 轮,其中改对 {right}(改判精度 {100*right/max(fired,1):.0f}%);'
              f'无区分实例未参与 {len(band)-len(recs)} 轮')
        print(f'  参照:前二团上限 {100*top2/len(band):.1f}% / 池内有正解 {100*orc/len(band):.1f}%')
        cons = [t for t in band if t in J and J[t]['choice'] is not None]
        print(f'  两序一致 {len(cons)}/{len(recs)};一致轮上判准 '
              f'{100*sum(ok(CL[t]["reps"][J[t]["choice"]], t) for t in cons)/max(len(cons),1):.1f}%'
              f'(该子集数票基线 {100*sum(ok(CL[t]["reps"][0], t) for t in cons)/max(len(cons),1):.1f}%)')

if __name__ == '__main__': main()
