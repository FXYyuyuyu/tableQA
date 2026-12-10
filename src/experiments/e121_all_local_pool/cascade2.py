import json
from collections import defaultdict
S = '/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad'
CH = json.load(open(f'{S}/e115/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
DLG = defaultdict(list)
for t, r in enumerate(R): DLG[str(r['dialog_id'])].append(t)
for k in DLG: DLG[k].sort(key=lambda t: R[t]['turn_id'])
CHS = [('e055 词面k6','e115c_e055_local','e115b_first_pool_form'),('e054 词面k4','e115g_e054_local','e115d_e054_fp'),
       ('e056 词面k8','e115h_e056_local','e115e_e056_fp'),('e057 向量k6','e115i_e057_local','e120_e057_fp_embed'),
       ('e020 同构k2','e121b_e020_local','e121a_e020_fp')]
ts = lambda n,t: bool(CH[n]['ts'].get(str(t), False))
sq = lambda n,t: (CH[n]['sql'].get(str(t),'') or '').strip()
print(f'{"通道":<13}{"首轮净轮数":>10}{"追问轮净":>9}  其中来自:{"首轮✗→✓":>9}{"首轮✓→✗":>9}{"首轮未变对错·SQL变了":>21}{"首轮SQL全同":>12}')
for nm,a,b in CHS:
    f0 = sum(ts(b,v[0])-ts(a,v[0]) for v in DLG.values())
    cat = defaultdict(int); nsame = 0
    for v in DLG.values():
        t0 = v[0]
        c = 'up' if (not ts(a,t0) and ts(b,t0)) else 'dn' if (ts(a,t0) and not ts(b,t0)) else ('same_sql' if sq(a,t0)==sq(b,t0) else 'form')
        if c=='same_sql': nsame += 1
        for t in v[1:]: cat[c] += ts(b,t)-ts(a,t)
    print(f'{nm:<15}{f0:>+10}{sum(cat.values()):>+9}          {cat["up"]:>+9}{cat["dn"]:>+9}{cat["form"]:>+21}{cat["same_sql"]:>+12}  (首轮SQL未变的对话 {nsame})')
