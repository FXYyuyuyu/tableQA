from portfolio import *
from collections import defaultdict
datasets=('sparc','cosql'); axes=['历史 SQL','思考模式','先定义输出单位','原库样例']
lines=['# e499 候选池生成对照','','下列第一组结果为分层面板内的计数。每集训练 8 轮、dev 30 轮；各场景与生成预算见 PROTOCOL.md。TS 在确定性修复后评分。','','## 训练面板内的四个主效应','','对每个因素，将其余三位固定；每个数据集有 8 个前缀 × 8 组配对。表中是从 0 切至 1 后槽位 TS 的赢/输，括号内是新增/丢失正确解的全错层配对数。同一前缀重复出现，不能当作 64 个独立样本。','','| 因素 | SParC | CoSQL |','|---|---|---|']
for j,name in enumerate(axes):
    cells=[]
    for ds in datasets:
        data=read(H/f'result_train_{ds}.json');pan=read(H/f'panel_train_{ds}.json');cat={str(r['i']):r['cat'] for r in pan['rows']};c=Counter()
        for i,ar in data['rows'].items():
            for a in ar:
                if len(a)!=4 or not a.isdigit() or a[j]!='0':continue
                b=a[:j]+'1'+a[j+1:];x,y=ar[a]['y'],ar[b]['y']
                if x!=y:c['w' if y else 'l']+=1;c[(cat[i],y)]+=1
        cells.append(f"{c['w']}/{c['l']} ({c['blind',True]}/{c['blind',False]})")
    lines.append('| '+' | '.join([name]+cells)+' |')
lines+=['','## 分离的 dev 面板','','每格为单槽正确数 / 新覆盖轮数 / 与原错槽同错同簇的链对数 / 追加票后的提交赢:输。七链全错层每集 12 轮。pair 行的正确数及覆盖按并集计，追加两票。','','| 配置 | SParC | CoSQL |','|---|---|---|']
for a in ARMS+['pair']:
    cells=[]
    for ds in datasets:
        c=read(H/f'result_dev_{ds}.json')['counts'][a]
        cells.append(f"{c['correct']} / {c['newcover']} / {c['samewrong']} / {c['win']}:{c['loss']}")
    lines.append('| '+' | '.join([a]+cells)+' |')
portfolio=read(H/'portfolio.json')
lines+=['','训练合并选出的固定七槽替换方案为 '+portfolio['choice']+'（斜杠后为原 P 槽号）。']
for split in ('train','dev'):
    for ds in datasets:
        c=portfolio['scores'][split][ds][portfolio['choice']]
        lines.append(f"- {split} {ds} 覆盖新增/丢失 {c['gain']}/{c['lost']}，配对同预算投票赢/输 {c['win']}/{c['loss']}。")
lines+=['','## 全错轮新增覆盖与截断','','列出 dev 的全部救回病例。多个配置解出同一轮只计一次。']
for ds in datasets:
    p=read(H/f'panel_dev_{ds}.json');data=read(H/f'result_dev_{ds}.json')['rows']
    cases=[]
    for r in p['rows']:
        wins=[a for a,x in data[str(r['i'])].items() if x['y']]
        if r['cat']=='blind' and wins:
            cases.append(r['i']);lines.append(f"- {ds} {r['db']} 对话 {r['did']}，轮索引 {r['tid']}，{r['q'][-1]}。正确候选 {', '.join(wins)}。")
    lines.append(f'- {ds} 全变体并集新增 {len(cases)}/12。')
for split in ('train','dev'):
    for ds in datasets:
        data=read(H/f'result_{split}_{ds}.json')['rows'];xs=[v for arms in data.values() for v in arms.values()]
        used=sum('prior_answer as (' in v['sql'].lower() for arms in data.values() for a,v in arms.items() if a.startswith('view'))
        lines.append(f"- {split} {ds} 生成 {len(xs)} 个，达到 token 上限 {sum(x['cut'] for x in xs)} 个；两条关系臂在修复后保留显式 prior_answer CTE 的输出 {used} 个。")
(H/'RESULTS.md').write_text('\n'.join(lines)+'\n')
