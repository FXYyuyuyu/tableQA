#!/usr/bin/env python3
"""e156-E:首轮的账(dev,零 GPU)。部署逐轮 TS = deploy_ts.json;链内 TS = chan_eval。"""
import json, os, sys
from collections import Counter, defaultdict
sys.path.insert(0, 'src/experiments/e149_oracle_anatomy')
import anatomy as A
keys, META, SQL, TSL = A.load('dev')
DEP = {(x.split('|')[0], int(x.split('|')[1])): v for x, v in json.load(open('src/experiments/e156_im_anatomy/deploy_ts.json')).items()}
D = defaultdict(list)
for k in keys: D[k[0]].append(k)
first = [ks[0] for ks in D.values()]
orc = {k: any(TSL[(n, k)] for n in A.NM) for k in keys}
w = [k for k in first if not DEP[k]]
print(f'首轮 {len(first)} 轮:部署对 {100*sum(DEP[k] for k in first)/len(first):.1f}%;错 {len(w)} 轮 = 池里有答案(选择没选中){sum(orc[k] for k in w)} / 池里没有 {sum(not orc[k] for k in w)}')
multi = [ks for ks in D.values() if len(ks) > 1]
fw = [ks for ks in multi if not DEP[ks[0]]]
print(f'多轮对话 {len(multi)} 段;首轮错的 {len(fw)} 段,这些段里后续轮部署仍对的比例 {100*sum(DEP[k] for ks in fw for k in ks[1:])/max(sum(len(ks)-1 for ks in fw),1):.1f}%'
      f'(首轮对的段 {100*sum(DEP[k] for ks in multi if DEP[ks[0]] for k in ks[1:])/max(sum(len(ks)-1 for ks in multi if DEP[ks[0]]),1):.1f}%)')
only_first = sum(1 for ks in D.values() if not DEP[ks[0]] and all(DEP[k] for k in ks[1:]))
print(f'只错首轮的对话 {only_first} 段(首轮修好即整段对)')
print('\n链内级联:同一条链,上一轮对/错时下一轮的正确率(追问轮)')
for n in A.NM:
    a = b = na = nb = 0
    for ks in D.values():
        for p, k in zip(ks, ks[1:]):
            if TSL[(n, p)]: a += TSL[(n, k)]; na += 1
            else: b += TSL[(n, k)]; nb += 1
    print(f'  {n:<10} 上轮对 {100*a/na:5.1f}%  上轮错 {100*b/nb:5.1f}%  差 {100*(a/na-b/nb):+.1f}')
# 如果每条链的首轮都换成正确的,后续靠链内级联能多对多少(粗估:用上轮对/错条件率差 × 受影响轮数)
