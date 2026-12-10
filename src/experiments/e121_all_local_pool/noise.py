import json
from collections import defaultdict
S='/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad'
CH=json.load(open(f'{S}/e115/chan_eval.json',encoding='utf-8'))
R=[json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl',encoding='utf-8')]
DLG=defaultdict(list)
for t,r in enumerate(R): DLG[str(r['dialog_id'])].append(t)
for k in DLG: DLG[k].sort(key=lambda t:R[t]['turn_id'])
CHS=[('e055','e115c_e055_local','e115b_first_pool_form'),('e054','e115g_e054_local','e115d_e054_fp'),
     ('e056','e115h_e056_local','e115e_e056_fp'),('e057','e115i_e057_local','e120_e057_fp_embed'),
     ('e020','e121b_e020_local','e121a_e020_fp')]
ts=lambda n,t:bool(CH[n]['ts'].get(str(t),False)); sq=lambda n,t:(CH[n]['sql'].get(str(t),'') or '').strip()
print('首轮 SQL 逐字相同的对话内(后续提示词也完全相同 ⇒ 差异只能来自解码不确定性):')
print(f'{"通道":<8}{"这类对话":>8}{"其追问轮":>8}{"SQL 变了":>9}{"✗→✓":>6}{"✓→✗":>6}{"净":>6}')
for nm,a,b in CHS:
    dl=[v for v in DLG.values() if sq(a,v[0])==sq(b,v[0])]
    tt=[t for v in dl for t in v[1:]]
    ch=sum(1 for t in tt if sq(a,t)!=sq(b,t)); g=sum(1 for t in tt if not ts(a,t) and ts(b,t)); l=sum(1 for t in tt if ts(a,t) and not ts(b,t))
    print(f'{nm:<8}{len(dl):>8}{len(tt):>8}{ch:>9}{g:>6}{l:>6}{g-l:>+6}')
