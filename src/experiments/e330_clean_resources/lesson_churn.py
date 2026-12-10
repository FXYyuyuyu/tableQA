#!/usr/bin/env python3
"""e330 步骤 3:经验库(首轮注入)逐轮翻动 —— 同链有 / 无经验两版运行的首轮 TS 对错，赢 / 输各多少;
并按 e327 headroom.kind(胜者 vs gold 的差异类)看翻动落在哪类(投影 / 重数 / 排序 = 习惯类;集合 / 其他 = 语义类)。"""
import json, os, sys, importlib.util as iu
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e278_train_testsuite']
import sel as S
sp = iu.spec_from_file_location('h327', 'src/experiments/e327_cosql_followup_gen/headroom.py'); H = iu.module_from_spec(sp); sp.loader.exec_module(H)
PAIRS = [('SParC dev', 'dev', 'e139_e055fp', 'e215d_e055fp_lessonfirst'), ('SParC train 镜像', 'train', 'e147_e055fp', 'e216_e055fp_firstA'),
         ('CoSQL dev', 'dev', 'e220c_e055fp', 'e220c_e055fp_lesson')]
if __name__ == '__main__':
    for nm, sp_, a, b in PAIRS:
        TA = S.prepare(sp_, runs=[a] * 8, tag='e330_' + a); TB = S.prepare(sp_, runs=[b] * 8, tag='e330_' + b)
        if sp_ == 'train':
            TS = json.load(open('src/experiments/e278_train_testsuite/ts_labels_train.json'))
            for T in (TA, TB):
                for t in T: t['cands'][0]['ok'] = bool(TS.get('\x1f'.join((t['cands'][0]['sql'], t['gold'], t['db'])), t['cands'][0]['ok']))
        A = {(t['did'], t['tid']): t for t in TA}; c = Counter(); kw = Counter(); kl = Counter()
        for t in TB:
            k = (t['did'], t['tid'])
            if k not in A: continue
            x, y = A[k]['cands'][0], t['cands'][0]; f = 'first' if t['tid'] == 0 else 'follow'
            c[f + 'n'] += 1; c[f + 'a'] += x['ok']; c[f + 'b'] += y['ok']
            if f == 'first' and x['ok'] != y['ok']:
                (kw if y['ok'] else kl).update(H.kind(x['sql'] if y['ok'] else y['sql'], t['gold']))
                c['赢' if y['ok'] else '输'] += 1
        n = c['firstn']
        print(f"{nm}:首轮 {n} 无经验 {100*c['firsta']/n:.2f} → 有经验 {100*c['firstb']/n:.2f}(赢 {c['赢']} / 输 {c['输']},翻动 {100*(c['赢']+c['输'])/n:.1f}%)| 追问 {100*c['followa']/max(1,c['follown']):.2f} → {100*c['followb']/max(1,c['follown']):.2f}")
        print('   赢的轮(无经验版错在):', dict(kw.most_common()), '\n   输的轮(有经验版错在):', dict(kl.most_common()), flush=True)
