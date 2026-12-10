"""复刻栈 S.select(prune=False, use_route=False, UGROUND/IXPREF/NOJ2/NOR4PREF)的快速精确实现,输入为 feat.py 预计算特征。
cands = [(F, ok), ...] 按槽位顺序(槽位 = 下标)。返回所选候选的 ok。"""
from collections import defaultdict, Counter


def select(cands):
    g = defaultdict(list)
    for j, (F, _) in enumerate(cands):
        if F is not None: g[F['sig']].append(j)
    if not g: return cands[0][1]
    s_ = max(g, key=lambda s: (len(g[s]), -min(g[s]))); mem = g[s_]
    if cands[mem[0]][0]['empty']:
        h = defaultdict(list)
        for j, (F, _) in enumerate(cands):
            if F is not None: h[(F['sig'], F['kp4'])].append(j)
        mem = h[max(h, key=lambda s: (len(h[s]), -min(h[s])))]
    if len(mem) < 2: return cands[mem[0]][1]
    cc = Counter(cands[j][0]['cols'] for j in mem)
    t = max(cc.items(), key=lambda kv: kv[1])[0]
    mem = [j for j in mem if cands[j][0]['cols'] == t] or mem
    return cands[max(mem, key=lambda j: (*cands[j][0]['rep'], -j))][1]
