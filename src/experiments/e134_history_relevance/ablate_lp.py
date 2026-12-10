#!/usr/bin/env python3
"""e134-2:提示词逐部件诊断(不生成,只算对数概率)。
对最强路线 e057 首轮池的每个追问轮,构造"完整提示"与若干"去掉某一部件"的提示,
比较 gold SQL 在各提示下的平均对数概率。Δ≈0 = 该部件对模型无影响(无效);Δ<0 = 去掉后变差(该部件有用)。"""
import json, os, re, sys, random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import urllib.request
sys.path.insert(0, 'src'); sys.path.insert(0, '.')
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.gen.structured import StructuredPrompter
from transformers import AutoTokenizer
TH = re.compile(r'(?s)<think>.*?</think>\s*')
cfg = RunConfig.from_yaml('src/runs/e120_e057_fp_embed/config.yaml', run_name='e134_probe')
PP = StructuredPrompter(cfg)
tok = AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b')
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
TR = defaultdict(dict)
for l in open('src/runs/e120_e057_fp_embed/traces.jsonl', encoding='utf-8'):
    t = json.loads(l); TR[str(t['dialog_id'])][t['turn_id']] = t
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
IDX = [t for t, r in enumerate(R) if r['turn_id'] > 0]
random.Random(0).shuffle(IDX)
SAMP = IDX[:400]
def inter_for(t, variant):
    r = R[t]; did, j = str(r['dialog_id']), r['turn_id']
    out = []
    for k in range(j):
        resp = TR[did][k]['response'] or ''
        dist = j - k
        if variant == 'win1' and dist > 1: continue
        if variant == 'win1q' and dist > 1: resp = ''
        if variant == 'no_think_old' and dist > 1: resp = TH.sub('', resp).strip()
        if variant == 'no_think_all': resp = TH.sub('', resp).strip()
        if variant == 'no_think_last' and dist == 1: resp = TH.sub('', resp).strip()
        if variant == 'no_sql_old' and dist > 1:
            resp = re.sub(r'(?im)^\s*SQL\s*:.*$', 'SQL: (omitted)', resp)
        out.append({'utterance': TR[did][k]['question'], 'query': resp})
    out.append({'utterance': r['question']})
    return out
def build(t, variant):
    msgs = PP.build(R[t]['db_id'], inter_for(t, variant))
    if variant == 'no_demos':
        msgs[-1]['content'] = 'Question: ' + R[t]['question']
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
def score(a):
    prm, gold = a
    body = json.dumps({'model': 'Qwen3-8B', 'prompt': prm + 'SQL: ' + gold + '<|im_end|>', 'max_tokens': 1,
                       'temperature': 0, 'prompt_logprobs': 0}).encode()
    for _ in range(3):
        try:
            r = json.loads(op.open(urllib.request.Request('http://127.0.0.1:8017/v1/completions', body,
                                                          {'Content-Type': 'application/json'}), timeout=180).read()); break
        except Exception: r = None
    if r is None: return a, None
    pl = r['choices'][0]['prompt_logprobs']
    n = len(tok(prm, add_special_tokens=False)['input_ids'])
    lps = [list(x.values())[0]['logprob'] for x in pl[n:] if x]
    return a, sum(lps[1:-1]) / max(len(lps) - 2, 1)
VAR = ['full', 'no_think_old', 'no_think_all', 'no_think_last', 'win1q', 'win1', 'no_sql_old', 'no_demos']
jobs = []
for t in SAMP:
    for v in VAR: jobs.append((t, v))
prompts = {(t, v): build(t, v) for t, v in jobs}
print(f'样本 {len(SAMP)} 轮 × {len(VAR)} 变体 = {len(jobs)} 次打分', flush=True)
with ThreadPoolExecutor(max_workers=32) as ex:
    res = dict(ex.map(score, [(prompts[(t, v)], R[t]['gold']) for t, v in jobs]))
S = {}
for t, v in jobs: S[(t, v)] = res.get((prompts[(t, v)], R[t]['gold']))
D = lambda t: min(R[t]['turn_id'], 3)
print(f'\ngold SQL 的平均对数概率,相对"完整提示"的变化(越负 = 该部件越有用;≈0 = 无效)')
print(f'{"去掉的部件":<26}{"全部追问轮":>12}{"轮1":>10}{"轮2":>10}{"轮3+":>10}{"提示词省下 token":>16}')
for v in VAR[1:]:
    row = []
    for grp in ('all', 1, 2, 3):
        idx = [t for t in SAMP if (grp == 'all' or D(t) == grp) and S[(t, 'full')] is not None and S[(t, v)] is not None]
        row.append(sum(S[(t, v)] - S[(t, 'full')] for t in idx) / max(len(idx), 1))
    sav = sum(len(tok(prompts[(t, 'full')])['input_ids']) - len(tok(prompts[(t, v)])['input_ids']) for t in SAMP[:80]) / 80
    print(f'{v:<28}' + ''.join(f'{x:>+10.4f}' for x in row) + f'{sav:>14.0f}')
