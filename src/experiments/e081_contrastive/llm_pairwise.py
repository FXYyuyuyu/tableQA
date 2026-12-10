#!/usr/bin/env python3
"""e081 step 29 (Q2): LLM PAIRWISE comparison as the reranker. READY TO RUN - needs a Qwen3-8B
endpoint (local vLLM or DASHSCOPE_API_KEY). Blocked at authoring time: both GPUs held by another
user's 27B service, no API key in env.

Two arenas, deliberately separated because step 26 showed they are very different sizes:
  --arena intra : reorder INSIDE the largest cluster.  Surface = 95 turns, ~1.5pp still open.
  --arena cross : choose BETWEEN clusters.             Surface = 101 turns, 8.40pp open. THE PRIZE.

Design notes that matter for a fair test:
  * pairwise, not pointwise (that is the whole premise)
  * BOTH ORDERS asked, and a pair only counts as decided if the two orders agree - this measures and
    removes position bias, which is the standard failure mode of LLM-as-judge
  * candidates are shown with their EXECUTION RESULT (head rows), since step 18 established the SQL
    surface alone carries nothing
  * the model never sees gold; scoring is a Copeland count of pairwise wins
  * gate: must beat the current rule by >0 on the arena AND clear a 51% pairwise accuracy floor -
    prior art in this repo (G1 arbiters) all failed exactly that floor
"""
import argparse, json, os, re, sys, itertools
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
POOL = list(range(8))
by = defaultdict(dict)
for r in R: by[r['dialog_id']][r['turn_id']] = r

SYS = ("You compare two candidate SQL queries for the SAME question in a multi-turn dialogue over a "
       "database. Both are valid SQL and both execute. Decide which one better answers the CURRENT "
       "question given the dialogue so far. Consider: does it return the right columns, the right "
       "granularity, and does it inherit or drop the previous turn's constraints correctly. "
       "Answer with exactly one token: A or B.")


def head(sql, db, k=4):
    e = executor.run(sql or '', db)
    if e.status != 'ok': return '(execution error)'
    if not e.rows: return '(empty result)'
    cols = ' | '.join(e.columns)
    rows = '\n'.join(' | '.join(r) for r in e.rows[:k])
    return f'{cols}\n{rows}' + (f'\n... ({len(e.rows)} rows)' if len(e.rows) > k else '')


def prompt(r, a, b):
    hist = []
    for t in sorted(by[r['dialog_id']]):
        if t >= r['turn_id']: break
        p = by[r['dialog_id']][t]
        g = defaultdict(list)
        for i in POOL:
            if p['cands'][i]['sig'] is not None: g[p['cands'][i]['sig']].append(i)
        pick = min(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]) if g else 0
        hist.append(f'Q{t+1}: {p["question"]}\nSQL{t+1}: {p["cands"][pick]["sql"]}')
    return [{'role': 'system', 'content': SYS},
            {'role': 'user', 'content':
             (f'Database: {r["db_id"]}\n\n' + ('Dialogue so far:\n' + '\n'.join(hist) + '\n\n' if hist else '')
              + f'CURRENT question: {r["question"]}\n\n'
              + f'Candidate A:\n{a}\nResult of A:\n{head(a, r["db_id"])}\n\n'
              + f'Candidate B:\n{b}\nResult of B:\n{head(b, r["db_id"])}\n\n'
              + 'Which better answers the CURRENT question? Answer A or B.')}]


def verdict(txt):
    """under think the answer follows </think>; take the last standalone A/B token"""
    t = re.sub(r'(?s)<think>.*?</think>', ' ', txt or '')
    m = re.findall(r'\b([AB])\b', t.upper())
    return m[-1] if m else ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arena', choices=['intra', 'cross'], default='cross')
    ap.add_argument('--backend', choices=['vllm', 'dashscope'], default='vllm')
    ap.add_argument('--base_url', default='http://localhost:8000/v1')
    ap.add_argument('--model', default='Qwen3-8B')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='')
    ap.add_argument('--think', action='store_true')
    ap.add_argument('--gapmax', type=int, default=99)
    a = ap.parse_args()
    if a.backend == 'dashscope':
        from mtsql.llm.dashscope_client import DashScopeClient
        llm = DashScopeClient(model=a.model, think=a.think)
        call = lambda m: llm.chat(m, max_tokens=(1500 if a.think else 8), think=a.think)
    else:
        from mtsql.llm.client import LLMClient
        llm = LLMClient(model=a.model, base_url=a.base_url, api_key='x', think=a.think)
        call = lambda m: llm.chat(m, max_tokens=(1500 if a.think else 8), think=a.think)

    def cl(r):
        g = defaultdict(list)
        for i in POOL:
            if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
        return g

    tasks = []
    for r in R:
        g = cl(r)
        if not g: continue
        mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        if a.arena == 'intra':
            ok = [i for i in mem if r['cands'][i]['ts']]
            if not (ok and len(ok) < len(mem)): continue     # only MIXED clusters matter
            tasks.append((r, mem))
        else:
            reps = [min(v) for v in g.values()]              # one representative per cluster
            if len(reps) < 2: continue
            if not any(r['cands'][i]['ts'] for i in reps): continue
            tasks.append((r, reps))
    if a.gapmax < 99:                       # only the near-tie hard cases
        keep = []
        for r, mem in tasks:
            g = cl(r); sz = sorted((len(v) for v in g.values()), reverse=True)
            if len(sz) < 2 or sz[0] - sz[1] <= a.gapmax: keep.append((r, mem))
        tasks = keep
    if a.limit: tasks = tasks[:a.limit]
    print(f'arena={a.arena}  turns={len(tasks)}  '
          f'pairs={sum(len(m)*(len(m)-1)//2 for _, m in tasks)*2} (both orders)', flush=True)

    def judge(job):
        r, mem = job
        win = Counter(); flips = dec = 0; log = []; nerr = 0
        for x, y in itertools.combinations(mem, 2):
            sx, sy = r['cands'][x]['sql'], r['cands'][y]['sql']
            try:
                o1 = verdict(call(prompt(r, sx, sy)))
                o2 = verdict(call(prompt(r, sy, sx)))
            except Exception as e:
                nerr += 1; log.append({'x': x, 'y': y, 'err': str(e)[:100]}); continue
            if o1 == 'A' and o2 == 'B': win[x] += 1; dec += 1; v = x
            elif o1 == 'B' and o2 == 'A': win[y] += 1; dec += 1; v = y
            else: flips += 1; v = None
            log.append({'x': x, 'y': y, 'o1': o1, 'o2': o2, 'winner': v,
                        'x_ts': r['cands'][x]['ts'], 'y_ts': r['cands'][y]['ts']})
        best = max(mem, key=lambda i: (win[i], -i))
        cur = min(mem)
        rec = {'dialog_id': r['dialog_id'], 'turn_id': r['turn_id'], 'db_id': r['db_id'],
               'question': r['question'], 'mem': list(mem),
               'sizes': [len([i for i in POOL if r['cands'][i]['sig'] == r['cands'][m]['sig']])
                         for m in mem],
               'wins': {str(k): v for k, v in win.items()}, 'best': best, 'cur': cur,
               'best_ts': r['cands'][best]['ts'], 'cur_ts': r['cands'][cur]['ts'],
               'oracle_ts': any(r['cands'][i]['ts'] for i in mem),
               'flips': flips, 'decided': dec, 'errors': nerr, 'pairs': log}
        return r, best, cur, flips, dec, rec

    ok_llm = ok_cur = n = fl = dc = nerr = 0
    out = a.out or f'src/experiments/e081_contrastive/llm_pairwise_{a.arena}.jsonl'
    fh = open(out, 'w', encoding='utf-8')
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for r, best, cur, flips, dec, rec in ex.map(judge, tasks):
            n += 1; fl += flips; dc += dec; nerr += rec['errors']
            ok_llm += r['cands'][best]['ts']; ok_cur += r['cands'][cur]['ts']
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n'); fh.flush()
            if n % 20 == 0:
                print(f'  {n}/{len(tasks)}  LLM {100*ok_llm/n:.1f}  当前规则 {100*ok_cur/n:.1f}  '
                      f'翻转率 {100*fl/max(fl+dc,1):.1f}%  失败 {nerr}', flush=True)
                if nerr > 0.02 * max(fl + dc + nerr, 1) and n > 40:
                    print('  !! API 失败率 >2%,中止(静默失败会污染结论)', flush=True)
                    break
    fh.close()
    print(f'  逐轮记录已存 {out}', flush=True)
    print(f'\n=== arena={a.arena}  {n} 轮 ===')
    print(f'  LLM 两两对比 Copeland : {100*ok_llm/max(n,1):.2f}%')
    print(f'  当前规则(同一 arena)  : {100*ok_cur/max(n,1):.2f}%')
    print(f'  位置偏置翻转率        : {100*fl/max(fl+dc,1):.1f}%  (两序不一致的比例)')
    print(f'  API 调用失败 {nerr}')
    print(f'  => 门槛:必须 > 当前规则,且翻转率显著低于 50%')


if __name__ == '__main__':
    main()
