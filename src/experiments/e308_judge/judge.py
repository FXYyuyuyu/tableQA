#!/usr/bin/env python3
"""e308 同模型判别(预注册见 PREREG.md):近平票轮(票数 W − 票数 R ≤ 1)上,让同一个 Qwen3-8B 看两条候选及其原库执行结果,
判断哪条回答了当前问句;两种顺序都选次大簇 R 才改选。
用法:judge.py <split> run   —— 生成 / 续跑判别调用(缓存 calls_<split>.jsonl)
      judge.py <split> eval  —— 按预注册口径评估(train 自造测试库标签 / dev 官方标签)
      judge.py dev deploy    —— 过门后:改选写入 pred_e308_X.sql(基于 e286 提交),后续走 e307b 的写法改写链"""
import json, os, re, sqlite3, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e286_em_select')]
E = os.path.join(REPO, 'src/experiments/e308_judge')
SYSTEM = ("You verify answers in a multi-turn text-to-SQL conversation over a SQLite database. For the CURRENT question you are given two "
          "candidate SQL queries together with what each returns on the database. Decide which result correctly answers the current "
          "question, read in the context of the conversation: which entities or rows are asked for, which conditions from earlier turns "
          "still apply, which columns should be shown, grouping, ordering and limits, and what is being counted. Judge only whether the "
          "result answers the question; ignore SQL style. End your reply with one final line: 'Answer: A' or 'Answer: B'.")


def dbp(db):
    return f'{REPO}/data/sparc/database/{db}/{db}.sqlite'


def run_sql(sql, db, n=1000):
    try:
        con = sqlite3.connect(f'file:{dbp(db)}?mode=ro', uri=True); con.text_factory = lambda b: b.decode(errors='ignore')
        t0 = time.time(); con.set_progress_handler(lambda: 1 if time.time() - t0 > 5 else 0, 10000)
        cur = con.execute(sql); rows = cur.fetchmany(n); cols = [d[0] for d in cur.description or []]; con.close()
        return rows, cols
    except Exception as e:
        return None, str(e)[:120]


def fmt_rows(rows, k=8):
    return '; '.join('(' + ', '.join(str(v)[:40] for v in r) + ')' for r in rows[:k]) + (' ...' if len(rows) > k else '')


def describe(sql, db, other_rows):
    rows, cols = run_sql(sql, db)
    if rows is None: return f'(execution error: {cols})', []
    s = f'{len(rows) if len(rows) < 1000 else "1000+"} row(s); columns {cols}' + (f'; rows: {fmt_rows(rows)}' if rows else '')
    if other_rows is not None:
        only = list((Counter(map(tuple, rows)) - Counter(map(tuple, other_rows))).elements())
        if only and len(only) < len(rows): s += f'\n  rows not returned by the other query ({len(only)}): {fmt_rows(only, 5)}'
    return s, rows


def items(split):
    """近平票轮:(key, db, 对话至今, 当前问句, W 代表 SQL, R 代表 SQL, W 对, R 对, 票数)。"""
    import em_class as EC
    S, T = EC.load(split)
    sub = {}
    for t in T: sub[(t['did'], t['tid'])] = S.select(t)['sql']
    out = []
    for t in T:
        info = {}; ch = S.select(t, info=info); g = info.get('groups', {}); w = info.get('win')
        if w is None or len(g) < 2: continue
        cands = [dict(c) for c in t['cands']]
        if t.get('route') and t['route']['sql']: cands[0] = dict(t['route'], slot=0)
        r = sorted([k for k in g if k != w], key=lambda k: (-len(g[k]), min(cands[j]['slot'] for j in g[k])))[0]
        if len(g[w]) - len(g[r]) > 1: continue
        rep = S.stage2([cands[j] for j in g[r]], t['db'])
        hist = [(x['q'], sub[(x['did'], x['tid'])]) for x in T if x['did'] == t['did'] and x['tid'] < t['tid']]
        out.append(dict(key=f"{t['did']}|{t['tid']}", db=t['db'], hist=hist, q=t['q'], W=ch['sql'], R=rep['sql'], wok=bool(ch['ok']), rok=bool(rep['ok']),
                        vw=len(g[w]), vr=len(g[r])))
    return S, T, out


def prompt(it, first, second, ddl):
    ra, rows_a = describe(first, it['db'], None)
    rb, rows_b = describe(second, it['db'], rows_a or None)
    ra, _ = describe(first, it['db'], rows_b or None)
    conv = '\n'.join(f'Q{i + 1}: {q}\nSQL{i + 1} (the system\'s answer at that turn): {s}' for i, (q, s) in enumerate(it['hist'])) or '(this is the first question)'
    user = (f'Database schema:\n{ddl}\n\nConversation so far:\n{conv}\n\nCurrent question: {it["q"]}\n\n'
            f'Query A:\n{first}\nResult A: {ra}\n\nQuery B:\n{second}\nResult B: {rb}\n\nWhich result correctly answers the current question?')
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]


def parse(content):
    body = re.sub(r'(?s)^.*</think>', '', content or '')
    m = re.findall(r'Answer:\s*\**\s*([AB])\b', body)
    return m[-1] if m else None


def run(split):
    import requests
    from mtsql.common import bootstrap_paths; bootstrap_paths()
    from mtsql.config import RunConfig
    from mtsql.gen.prompt import make_prompter
    pr = make_prompter(RunConfig.from_yaml(os.path.join(REPO, 'src/runs/e139_e005/config.yaml')))
    S, T, its = items(split)
    path = os.path.join(E, f'calls_{split}.jsonl')
    done = {(x['key'], x['order']) for x in map(json.loads, open(path))} if os.path.exists(path) else set()
    jobs = [(it, o) for it in its for o in ('WR', 'RW') if (it['key'], o) not in done]
    print(f'{split}:近平票轮 {len(its)},待调用 {len(jobs)}', flush=True)
    sess = requests.Session(); sess.trust_env = False
    ddl = {}

    def call(a):
        k, (it, o) = a
        if it['db'] not in ddl: ddl[it['db']] = pr._pm.get_db_prompt(pr._args, it['db'])
        first, second = (it['W'], it['R']) if o == 'WR' else (it['R'], it['W'])
        msgs = prompt(it, first, second, ddl[it['db']])
        port = 8017 + k % 2
        for _ in range(3):
            try:
                r = sess.post(f'http://localhost:{port}/v1/chat/completions', json=dict(model='Qwen3-8B', messages=msgs, temperature=0, max_tokens=4000), timeout=1200)
                return it, o, r.json()['choices'][0]['message']['content']
            except Exception as e:
                err = str(e)
        return it, o, f'ERROR {err}'
    with open(path, 'a', encoding='utf-8') as f, ThreadPoolExecutor(16) as ex:
        for n, (it, o, c) in enumerate(ex.map(call, enumerate(jobs)), 1):
            f.write(json.dumps(dict(key=it['key'], order=o, content=c, ans=parse(c)), ensure_ascii=False) + '\n'); f.flush()
            if n % 40 == 0: print(f'  {n}/{len(jobs)}', flush=True)
    print('完成', flush=True)


def decide(its, calls):
    """返回 {key: (A1, A2, 是否改选)};WR 顺序下选 B = 选 R;RW 顺序下选 A = 选 R。"""
    C = {(x['key'], x['order']): x['ans'] for x in calls}
    out = {}
    for it in its:
        a1, a2 = C.get((it['key'], 'WR')), C.get((it['key'], 'RW'))
        out[it['key']] = (a1, a2, a1 == 'B' and a2 == 'A')
    return out


def evaluate(split):
    S, T, its = items(split)
    calls = list(map(json.loads, open(os.path.join(E, f'calls_{split}.jsonl'))))
    D = decide(its, calls)
    c = Counter()
    for it in its:
        a1, a2, sw = D[it['key']]
        kind = 'R对' if it['rok'] and not it['wok'] else ('W对' if it['wok'] and not it['rok'] else '同对错')
        c[(kind, 'n')] += 1; c[(kind, 'sw')] += sw
        c[(kind, 'o1R')] += a1 == 'B'; c[(kind, 'o2R')] += a2 == 'A'; c[(kind, 'agree')] += (a1 == 'B') == (a2 == 'A')
        c['未解析'] += (a1 is None) + (a2 is None)
    nR, nW = c[('R对', 'n')], c[('W对', 'n')]
    sens = c[('R对', 'sw')] / max(nR, 1); fpr = c[('W对', 'sw')] / max(nW, 1)
    print(f'== {split}:近平票轮 {len(its)}(R 对 {nR} / W 对 {nW} / 同对错 {c[("同对错", "n")]});未解析 {c["未解析"]}')
    for kind in ('R对', 'W对'):
        n = max(c[(kind, 'n')], 1)
        print(f'   {kind}:顺序 WR 选 R {100*c[(kind, "o1R")]/n:.1f}%,顺序 RW 选 R {100*c[(kind, "o2R")]/n:.1f}%,两序一致 {100*c[(kind, "agree")]/n:.1f}%,两次都选 R {100*c[(kind, "sw")]/n:.1f}%')
    gain = c[('R对', 'sw')] - c[('W对', 'sw')]
    print(f'   改选(两次都选 R):改对 {c[("R对", "sw")]} / 改错 {c[("W对", "sw")]},净 {gain:+d};sens {sens:.3f} fpr {fpr:.3f};'
          f'按 W对:R对 = 2:1 推算 dev 改选精度 {100*sens/(sens + 2*fpr) if sens + fpr else 0:.1f}%')
    # 整段(对话级)影响:复刻提交 + 改选
    ok = {(t['did'], t['tid']): S.select(t)['ok'] for t in T}
    ok2 = dict(ok)
    for it in its:
        if D[it['key']][2]:
            d, j = it['key'].split('|'); ok2[(d, int(j))] = it['rok']
    Dg = defaultdict(list)
    for (d, j) in ok: Dg[d].append((d, j))
    im = lambda o: sum(all(o[k] for k in v) for v in Dg.values())
    print(f'   整段:{im(ok)} → {im(ok2)}(共 {len(Dg)} 段);逐轮 {sum(ok.values())} → {sum(ok2.values())}')
    if split == 'train':
        print(f'   门:净 ≥ +3 {"PASS" if gain >= 3 else "FAIL"};推算 dev 改选精度 > 50% {"PASS" if sens / (sens + 2 * fpr + 1e-9) > 0.5 else "FAIL"}')


def deploy():
    """dev:在 e286 提交(pred_e286_X.sql)上把改选轮换成 R 代表,写 pred_e308_X.sql。"""
    S, T, its = items('dev')
    calls = list(map(json.loads, open(os.path.join(E, 'calls_dev.jsonl'))))
    D = decide(its, calls)
    R = [json.loads(l) for l in open(os.path.join(REPO, 'src/experiments/e081_contrastive/cache.jsonl'))]
    by = defaultdict(dict)
    for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
    lines = [l.rstrip('\n') for l in open(os.path.join(REPO, 'src/experiments/e286_em_select/pred_e286_X.sql'), encoding='utf-8')]
    it_ = iter(lines); sub = []
    for i in range(max(by) + 1):
        if i > 0: next(it_)
        for j in sorted(by.get(i, {})): sub.append(next(it_))
    pos = {(str(r['dialog_id']), r['turn_id']): q for q, r in enumerate(R)}
    n = 0
    for it in its:
        if D[it['key']][2]:
            d, j = it['key'].split('|'); sub[pos[(d, int(j))]] = it['R']; n += 1
    it_ = iter(sub)
    with open(os.path.join(E, 'pred_e308_X.sql'), 'w', encoding='utf-8') as f:
        for i in range(max(by) + 1):
            if i > 0: f.write('\n')
            for j in sorted(by.get(i, {})): f.write(next(it_) + '\n')
    print(f'dev 改选 {n} 轮 → pred_e308_X.sql')


if __name__ == '__main__':
    sp, act = sys.argv[1], sys.argv[2]
    {'run': run, 'eval': evaluate}.get(act, lambda s: deploy())(sp)
