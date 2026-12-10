#!/usr/bin/env python3
"""e249 J5(train,零 GPU):检索邻居的投影类型能否比模型自己的投影更准(可部署的投影信息源)。
投影类型(与库无关):STAR / COUNT(只计数)/ AGG(只其他聚合)/ ENT_AGG(列 + 聚合)/ COLS(只列名),再并上"是否沿用上一轮投影"(KEEP / NEW)。
邻居 = e055fp 部署同款转移检索(本轮问句 + 上一轮问句,排除同库)top-k 的 gold;邻居类型 = 多数(平票取最相似)。
报:模型(e216A)类型准确率 vs 邻居类型准确率;二者不一致时谁对;按邻居一致度分层。用法:nb_proj_j5.py [k]"""
import json, os, sys
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e249_how_oracle', 'src/experiments/e248_ops_check']
K = int(sys.argv[1]) if len(sys.argv) > 1 else 6
sys.argv = sys.argv[:1] + ['train']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
import mtsql.planning.transition as TR
import proj_j5 as PJ


def ptype(p):
    if p is None: return None
    if '*' in p: return 'STAR'
    aggs = {x for x in p if '(' in x}; cols = p - aggs
    if aggs and not cols: return 'COUNT' if all(x.startswith('count(') for x in aggs) else 'AGG'
    if aggs and cols: return 'ENT_AGG'
    return 'COLS'


def full(cur, prev):
    t = ptype(cur)
    return None if t is None else (t, 'KEEP' if cur == prev else 'NEW')


cfg = RunConfig.from_yaml('src/runs/e216_e055fp_firstA/config.yaml'); pr = make_prompter(cfg); ti = pr._tindex
A = {(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open('src/runs/e216_e055fp_firstA/traces.jsonl'))}
fo = sorted((k for k in A if k[1] > 0), key=lambda k: (int(k[0]), k[1]))
C = Counter()
for k in fo:
    pk = (k[0], k[1] - 1); t = A[k]
    g = full(PJ.proj(t['gold']), PJ.proj(A[pk]['gold']))
    m = full(PJ.proj(t['pred_sql']), PJ.proj(A[pk]['pred_sql']))
    TR._TLS.exclude_db = t['db_id']
    nb = ti.retrieve(t['question'], K, from_rs=None, embed=cfg.transition_embed, prev_q=A[pk]['question'],
                     hybrid=getattr(cfg, 'transition_hybrid', False), bm25=getattr(cfg, 'transition_bm25', False))
    nt = [full(PJ.proj(e['cur_sql']), PJ.proj(e['prev_sql'])) for e in nb]
    nt = [x for x in nt if x is not None]
    if g is None or m is None or not nt: continue
    cnt = Counter(nt); top = max(cnt, key=lambda x: (cnt[x], -nt.index(x))); agree = cnt[top] / len(nt)
    C['n'] += 1; C['模型对'] += m == g; C['邻居对'] += top == g
    C['模型类对(只看形态)'] += m[0] == g[0]; C['邻居类对(只看形态)'] += top[0] == g[0]
    if m != top:
        C['不一致'] += 1; C['不一致·模型对'] += m == g; C['不一致·邻居对'] += top == g
        band = '邻居一致≥2/3' if agree >= 2 / 3 else '邻居一致<2/3'
        C[band, 'n'] += 1; C[band, '模型对'] += m == g; C[band, '邻居对'] += top == g
n = C['n']
print(f'train e055fp 追问 {n} 轮(k={K}):投影类型(形态×沿用)准确率 模型 {100*C["模型对"]/n:.1f}% / 邻居多数 {100*C["邻居对"]/n:.1f}%;'
      f'只看形态 模型 {100*C["模型类对(只看形态)"]/n:.1f}% / 邻居 {100*C["邻居类对(只看形态)"]/n:.1f}%')
print(f'   二者不一致 {C["不一致"]} 轮:模型对 {C["不一致·模型对"]} / 邻居对 {C["不一致·邻居对"]}')
for band in ('邻居一致≥2/3', '邻居一致<2/3'):
    print(f'     {band}:{C[band, "n"]} 轮  模型对 {C[band, "模型对"]} / 邻居对 {C[band, "邻居对"]}')
