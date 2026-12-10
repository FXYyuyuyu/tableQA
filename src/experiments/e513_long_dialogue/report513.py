import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_text())
docs=read('dialogues.json')
pred=read('predictions.json')
swap={(r['family'],r['condition']):r for r in read('swap.json')}
views={(r['family'],r['condition']):r for r in read('views.json')}
lookup={(r['family'],r['condition'],r['arm']):r for r in pred if r['final']}
base={(r['family'],r['condition'],r['turn']-1):r for r in pred if r['arm']=='base'}
assert len(docs)==len(swap)==80 and len(views)==60 and len(base)==480
def wl(x,y):
    return f'{sum(a and not b for a,b in zip(x,y))}/{sum(b and not a for a,b in zip(x,y))}'
natural=[];slices=[];txt=[];rel=[];depth=[];coverage=[]
audit=read('audit.json')
for ds in ('sparc','cosql'):
    for sp in ('train','dev'):
        a=audit['natural'][ds+'_'+sp]
        natural.append(f"| {ds} {sp} | {a['n']} | {a['mean']:.2f} | {a['median']} | {a['max']} | {a['ge7']} |")
    for level,(n,w,l) in audit['slices'][ds].items():slices.append(f'| {ds} | {level} | {n} | {w}/{l} |')
for subset in ('先导','留出'):
    matched=[d for d in docs if (d['db'] in ('fieldwork','health'))==(subset=='留出')]
    for c in ('short','near','far','explicit'):
        rows=[d for d in matched if d['condition']==c]
        def get(a):return [lookup[d['family'],c,a]['y'] for d in rows]
        b,p,s,u=map(get,('base','private','shared','single'))
        ns=[swap[d['family'],c] for d in rows];sy=[r['trajectory'][-1]['y'] for r in ns]
        anchors=sum(base[d['family'],c,d['anchor']]['y'] for d in rows)
        txt.append(f"| {subset} | {c} | {len(rows)} | {anchors} | {sum(b)} | {sum(p)} | {sum(s)} | {sum(u)} | {sum(x['active'] for x in ns)} | {sum(sy)} | {wl(sy,b)} |")
        if c=='explicit':continue
        vs=[views[d['family'],c] for d in rows]
        a,z,o=[[x[mode]['y'] for x in vs] for mode in ('private','shared','gold_binding')]
        rel.append(f"| {subset} | {c} | {len(rows)} | {sum(a)} | {sum(z)} | {sum(o)} | {wl(a,b)} | {wl(z,a)} | {sum(v['affected']>0 for v in vs)} |")
        ca,cz=[[any(x[m]['flags']) for x in vs] for m in ('private','shared')]
        coverage.append(f"| {subset} | {c} | {wl(cz,ca)} | {wl([y for x in vs for y in x['shared']['flags']],[y for x in vs for y in x['private']['flags']])} |")
    families=sorted({d['family'] for d in matched})
    for m in ('private','shared'):
        vals=lambda c:[views[f,c][m]['y'] for f in families]
        depth.append(f"| {subset} | {m} | {wl(vals('far'),vals('short'))} | {wl(vals('far'),vals('near'))} |")
lines=['# e513 长对话名单回指诊断','','20 个任务族，每族四份对话，共 80 段、480 个逻辑轮次。前三个领域用于探索，后两个领域共享任务模板、关系结构、模型和评分设置。四个实例世界分别评分，一条预测必须四个世界都与金标等价。所有名单和最终答案另用 Python 直接从表行计算核对。','','## 本地任务切分中的 SQL 轮数','','| 数据 | 段 | 平均 | 中位 | 最长 | 至少七轮 |','|---|---:|---:|---:|---:|---:|',*natural,'','已有 e511/e512 训练镜像复验，单向完整节点共享对同批独立臂。','','| 数据 | 轮序 | 观测轮数 | 提交赢/输 |','|---|---|---:|---:|',*slices,'','## 预测 SQL 节点的共享','','short 为三轮，名单和末题之间隔一问。near 为七轮，同样隔一问。far 与 explicit 均为七轮，间隔五问；explicit 末题重述定义，未触发定位卡。表中是末轮提交正确数。交接发生在名单定义后；私有定位和共享卡只在末轮使用。','','| 面板 | 条件 | 任务 | 名单轮基准正确 | 独立 | 私有定位 | 共识卡 | 单槽卡 | 交接触发 | 交接正确 | 交接对独立赢/输 |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',*txt,'','## 将名单暴露为可查询关系','','同一份末轮 SQL 绑定不同的预测名单。先导结果出来后增加该实验。金标绑定是仅供诊断的正控。私有表相对独立的变化包含提示和表示方式变化；共享相对私有才隔离跨链来源的增量。','','| 面板 | 条件 | 任务 | 私有表 | 共享表 | 金标绑定 | 私有表对独立赢/输 | 共享对私有赢/输 | 存在异簇受体的任务 |','|---|---|---:|---:|---:|---:|---:|---:|---:|',*rel,'','| 面板 | 条件 | 共享表对私有表覆盖增/损 | 单槽赢/输 |','|---|---|---:|---:|',*coverage,'','| 面板 | 名单来源 | 远距七轮对三轮赢/输 | 远距七轮对近距七轮赢/输 |','|---|---|---:|---:|',*depth,'','对话均由程序按模板生成，仅含一个命名名单。近距七轮和远距七轮的定义轮也处于不同上下文。只有三轮与远距七轮共享完全相同的定义前缀。七个轻量槽是同模型的受控生成方式，没有复现原 P1–P7 的完整提示、示例检索与修复器。观测标准、人工复核程度和测试分布均与原基准不同。']
(HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
