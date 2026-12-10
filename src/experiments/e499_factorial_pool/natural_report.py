"""Disjoint prefix validation for generation and upstream pool outcomes."""
from portfolio import *
from collections import defaultdict
def request_type(q):
    q=q.lower()
    if re.search(r'\b(how many|count|number of|average|sum|total|mean)\b',q):return '计数或度量'
    if re.search(r'\b(most|least|highest|lowest|largest|smallest|first|last|top|sort|order)\b',q):return '排序或极值词'
    if re.search(r'\b(name|names|id|ids|show|list|give)\b',q):return '列名或展示词'
    return '其他'
lines=['','## 按前缀抽取的额外 dev 面板','','各集按哈希抽取另 48 个有追问的对话，每段一轮，排除前述 30 段，抽取时不查看基线正确性。两组使用相同模型服务、贪心解码和上限。focus 将完整本轮问句和澄清从历史数组拆出单列；delta 在相同输入上进一步先还原前轮成员、再应用当前输出要求。两条非思考臂来自分析分层面板的归轮错误，未据此面板标签调整。','','| 配置 | SParC 单槽正确 / 新覆盖 / 追加后赢:输 | CoSQL 单槽正确 / 新覆盖 / 追加后赢:输 |','|---|---|---|']
data={};ps={}
for ds in ('sparc','cosql'):
    ps[ds]=read(H/f'panel_natural_{ds}.json')['rows']
    assert len(set(r['did'] for r in ps[ds]))==48
    assert not set(r['did'] for r in ps[ds])&set(r['did'] for r in read(H/f'panel_dev_{ds}.json')['rows'])
    data[ds]={}
    for suffix in ('','_focus','_thinking'):
        v=read(H/f'result_natural_{ds}{suffix}.json')
        for i,aa in v['rows'].items():data[ds].setdefault(i,{}).update(aa)
for a in ('1000','1010','1101','1111','viewback','focus','delta','focus_think','focus_think_rows'):
    cells=[]
    for ds in ('sparc','cosql'):
        counts=read(H/f"result_natural_{ds}{'_focus' if a in ('focus','delta') else '_thinking' if a.startswith('focus_think') else ''}.json")['counts'][a]
        cells.append(f"{counts['correct']} / {counts['newcover']} / {counts['win']}:{counts['loss']}")
    lines.append('| '+' | '.join([a]+cells)+' |')
for ds in ('sparc','cosql'):
    cats=Counter(r['cat'] for r in ps[ds]);lines+=['',f"{ds} 分层事后计数：全错 {cats['blind']}、错选 {cats['miss']}、原提交对 {cats['right']}。"]
    for b,a in [('1101','1111'),('1000','focus'),('focus','delta'),('focus','focus_think'),('focus_think','focus_think_rows')]:
        def wl(rows):
            return tuple(sum(x[a]['y']==v and x[b]['y']!=v for x in rows) for v in (True,False))
        w,l=wl(data[ds].values());sub=defaultdict(list)
        for r in ps[ds]:sub[request_type(r['q'][-1])].append(data[ds][str(r['i'])])
        lines.append(f"- {a} 相对 {b} 单槽赢/输 {w}/{l}；"+'，'.join(f'{t}（{len(x)}轮）{wl(x)[0]}/{wl(x)[1]}' for t,x in sorted(sub.items()))+'。')
    for r in ps[ds]:
        wins=[a for a,x in data[ds][str(r['i'])].items() if x['y']]
        if r['cat']=='blind' and wins:lines.append(f"- 新覆盖 {r['db']} 对话 {r['did']}，轮索引 {r['tid']}，{r['q'][-1]}；正确配置 {', '.join(wins)}。")
    ff=read(next(X.glob('e498*/features_dev_'+ds+'.json')))
    fired=[r for r in ps[ds] if len(ff[r['i']]['g'])>=2 and ff[r['i']]['bi']>=0 and len(ff[r['i']]['g'][0]['slots'])==len(ff[r['i']]['g'][1]['slots'])==len(ff[r['i']]['g'][ff[r['i']]['bi']]['slots'])]
    lines.append(f"- 已有领先平票且原提交位于领先簇的轮次 {len(fired)}/48；单张追加票要严格超过原领先簇只能在这种轮次生效。")
    # Apply the portfolio chosen on the training panel to these unseen dialogue prefixes.
    choice=read(H/'portfolio.json')['choice'];arm,slot=choice.split('/');slot=int(slot)-1
    _,_,pool,_=sources(ds,'dev');feat=read(next(X.glob('e498*/features_dev_'+ds+'.json')))
    c=Counter()
    for r in ps[ds]:
        i=r['i'];f=feat[i];pred=data[ds][str(i)][arm]
        sig=[signature(ds,r['db'],s) for s in pool[i]['sqls']];labels=f['flags'].copy()
        def outcome():
            votes=Counter(v for v in sig if v is not None)
            return next((labels[k] for k,s in enumerate(sig) if s in votes and votes[s]==max(votes.values())),False)
        orig=outcome();covered=any(labels)
        sig[slot]=signature(ds,r['db'],pred['sql']);labels[slot]=pred['y']
        now=outcome();c['w']+=now and not orig;c['l']+=orig and not now;c['g']+=any(labels) and not covered;c['d']+=covered and not any(labels)
    lines.append(f"- 训练选定的 {choice} 固定七槽替换，覆盖新增/丢失 {c['g']}/{c['d']}，同选择器逐轮赢/输 {c['w']}/{c['l']}。")
lines+=['','## 分层面板的焦点修订与评分核对','','focus 与 delta 的修订参考过 SParC flight_2 对话 18。最后两条思考臂是在看过未按标签抽样面板的初步结果后增加的，属于该面板上的探索。']
for ds in ('sparc','cosql'):
    c=read(H/f'result_dev_{ds}_focus.json')['counts']
    lines.append(f"- {ds} 分层开发面板 30 轮，focus 与 delta 单槽正确 {c['focus']['correct']}/{c['delta']['correct']}，新增覆盖 {c['focus']['newcover']}/{c['delta']['newcover']}。")
for split in ('train','dev'):
    graded=read(H/f'audit_{split}.labels')
    lines.append(f"- {split} 独立复算 {len(graded)} 条原提交的 TS，核对结果见 audit.log。")
lines+=['','## 六个原槽加一个按需候选','','探索性检查原 P4 固定替换与仅在其余六槽领先同票时替换。原七链与替换臂均采用相同执行投票及槽序。每臂当轮同为七次调用；P4 使用冻结的原生前缀，后续状态尚未闭环重生成。','','| 集合 | 辅助候选 / 触发门 | 替换轮数 / 48 | 覆盖新增/丢失 | 提交赢/输 |','|---|---|---|---|---|']
for ds,arms in read(H/'six.json').items():
    for a,c in arms.items():lines.append(f"| {ds} | {a} | {c['calls']} | {c['gain']}/{c['drop']} | {c['win']}/{c['loss']} |")
p=H/'RESULTS.md';p.write_text(p.read_text().split('\n## 按前缀抽取的额外 dev 面板')[0].rstrip()+'\n'+'\n'.join(lines)+'\n')
