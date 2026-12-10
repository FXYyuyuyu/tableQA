#!/usr/bin/env python3
"""e128 候选置信度打分:同一中性提示下对每个候选 SQL 做 teacher-forcing,取 SQL token 的对数概率。
提示 = 裸系统提示(e125 bare)+ schema + 历史(该池自己在前几轮选中的 SQL,因果)+ 当前问题;关 think。
分数:sum_lp / mean_lp(不含首 token 'SELECT' 与结束符,二者对所有候选近似常数)。"""
import json, os, sys, hashlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import urllib.request
sys.path.insert(0, 'src'); sys.path.insert(0, '.'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
from types import SimpleNamespace
from transformers import AutoTokenizer
HERE = 'src/experiments/e144_confidence_det'
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
POOLS = {
 'det': ['e139_e055fp', 'e139_plan2', 'e139_edit', 'e138a_full_hist', 'e139_e005', 'e139_e007', 'e141_chainrw_rwdemos', 'e137_bi_compedit'],
}
_OLD = {
 'cur': ['e115c_e055_local', 'e115g_e054_local', 'e115h_e056_local', 'e115i_e057_local', 'e121c_e005_local', 'e121d_e007_local', 'e121b_e020_local', 'e121e_nl_local'],
 'e127': ['e115b_first_pool_form', 'e118a_plan2', 'e117b_edit', 'e120_e057_fp_embed', 'e121c_e005_local', 'e121d_e007_local', 'e118b_rewrite', 'e118d_compedit'],
}
KEYS = sorted({k for v in POOLS.values() for k in v})
sql = lambda k, t: CH[k]['sql'].get(str(t), '') or ''
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, (None, None)
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, (((rows, len(cols)) if rows else ((), cols)), cols)
jobs = sorted({(sql(k, t), R[t]['db_id']) for k in KEYS for t in range(N)})
with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, jobs, chunksize=64))
SIG = lambda k, t: EXE[(sql(k, t), R[t]['db_id'])][0]
COL = lambda k, t: EXE[(sql(k, t), R[t]['db_id'])][1]
def pick(t, pool):
    g = defaultdict(list)
    for k in pool:
        if SIG(k, t) is not None: g[SIG(k, t)].append(k)
    if not g: return pool[0]
    s = max(g, key=lambda s: (len(g[s]), -min(pool.index(k) for k in g[s]))); mem = g[s]
    if len(mem) < 2: return mem[0]
    lv = [k for k in mem if COL(k, t) is not None]
    if len(lv) >= 2:
        top = Counter(COL(k, t) for k in lv).most_common(1)[0][0]; lv = [k for k in lv if COL(k, t) == top]
    else: lv = mem
    return max(lv, key=lambda k: (float(E.SIGN @ E.form(sql(k, t))), -pool.index(k)))
PICK = {p: [pick(t, POOLS[p]) for t in range(N)] for p in POOLS}
from mtsql.gen.plain_prompt import PlainPrompter
cfg = SimpleNamespace(dataset='sparc', model='Qwen3-8B', api_key='x', base_url='http://127.0.0.1:8017/v1',
                      run_dir='/tmp/claude-1008/e128_pp', bare=True, structured_demos=False)
os.makedirs(cfg.run_dir, exist_ok=True)
PP = PlainPrompter(cfg)
tok = AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b')
def prompt_for(p, t):
    r = R[t]; inter = []
    q0 = t - r['turn_id']
    for u in range(q0, t):
        inter.append({'utterance': R[u]['question'], 'query': sql(PICK[p][u], u)})
    inter.append({'utterance': r['question']})
    return tok.apply_chat_template(PP.build(r['db_id'], inter), tokenize=False, add_generation_prompt=True, enable_thinking=False)
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def score(args):
    prm, s = args
    if not s.strip(): return args, None
    body = json.dumps({'model': 'Qwen3-8B', 'prompt': prm + s + '<|im_end|>', 'max_tokens': 1,
                       'temperature': 0, 'prompt_logprobs': 0}).encode()
    for _ in range(3):
        try:
            r = json.loads(op.open(urllib.request.Request('http://127.0.0.1:8017/v1/completions', body,
                                                          {'Content-Type': 'application/json'}), timeout=120).read())
            break
        except Exception: r = None
    if r is None: return args, None
    pl = r['choices'][0]['prompt_logprobs']
    n_prompt = len(tok(prm, add_special_tokens=False)['input_ids'])
    lps = [list(x.values())[0]['logprob'] for x in pl[n_prompt:] if x]
    body_lp = lps[1:-1] if len(lps) > 2 else lps
    return args, (sum(body_lp), sum(body_lp) / max(len(body_lp), 1), len(body_lp), lps[-1] if lps else 0.0)
work = {}
for p, pool in POOLS.items():
    for t in range(N):
        prm = prompt_for(p, t)
        for k in pool:
            s = sql(k, t)
            if s.strip(): work[(prm, s)] = None
print(f'需打分的(提示, SQL)对 {len(work)}', flush=True)
with ThreadPoolExecutor(max_workers=48) as ex:
    for i, (a, v) in enumerate(ex.map(score, list(work))):
        work[a] = v
        if i % 2000 == 0: print(f'  {i}', flush=True)
out = {}
for p, pool in POOLS.items():
    for t in range(N):
        prm = prompt_for(p, t)
        for k in pool:
            s = sql(k, t)
            out[f'{p}|{t}|{k}'] = work.get((prm, s)) if s.strip() else None
json.dump(out, open(f'{HERE}/scores.json', 'w'))
json.dump(PICK, open(f'{HERE}/picks.json', 'w'))
print('写出 scores.json', flush=True)
