#!/usr/bin/env python3
"""e225 诊断(用户第 2 点):追问注入的净效应 = 被改动轮上的基准正确率 × 翻转概率。报每个运行(只用引擎一致的运行)在追问轮上:
SQL 被改动的轮数、这些轮上基准正确率 p0、注入后正确率 p1、改对/改错;若改动是无信息扰动,期望 p1 ≈ 改动轮在两侧的'可答对率'而与 p0 无关。"""
import json, os, sys
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e221_follow_lesson']
from diag import turns
ND = json.load(open('src/experiments/e193_baserate/nd_labels_train.json'))
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
RI = {(str(r['dialog_id']), r['turn_id']): str(i) for i, r in enumerate(R)}
def lab(split, run, k):
    return ND.get(f'{run}|{k[0]}|{k[1]}') if split == 'train' else CH[run]['ts'].get(RI[k])
def sqls(run): return {(str(t['dialog_id']), int(t['turn_id'])): t['pred_sql'] or '' for t in map(json.loads, open(f'src/runs/{run}/traces.jsonl'))}
CMP = [('train', 'e216_e055fp_firstA', ['e218_e055fp_followbank', 'e221_e055fp_F1', 'e221_e055fp_F2']),
       ('dev', 'e215d_e055fp_lessonfirst', ['e218d_e055fp_followbank', 'e221d_e055fp_F1', 'e221d_e055fp_F2', 'e222d_e055fp_intent', 'e224d_P', 'e224d_B1', 'e224d_H'])]
for split, base, runs in CMP:
    S0 = sqls(base); keys = [r[0] for r in turns(split) if r[0][1] > 0]
    p_all = sum(bool(lab(split, base, k)) for k in keys) / len(keys)
    print(f'## {split}:追问 {len(keys)} 轮,基准正确率 {100*p_all:.1f}%')
    for run in runs:
        S1 = sqls(run); ch = [k for k in keys if S0[k] != S1[k]]
        p0 = sum(bool(lab(split, base, k)) for k in ch) / len(ch); p1 = sum(bool(lab(split, run, k)) for k in ch) / len(ch)
        w = sum(bool(lab(split, run, k)) and not lab(split, base, k) for k in ch); l = sum(bool(lab(split, base, k)) and not lab(split, run, k) for k in ch)
        print(f'   {run:<26} 改动 {len(ch):>4} 轮({100*len(ch)/len(keys):.0f}%):基准 {100*p0:.1f}% → 注入 {100*p1:.1f}%  改对 {w} / 改错 {l}')
