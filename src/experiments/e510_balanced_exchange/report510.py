from pathlib import Path
import json
import random
from collections import Counter
HERE=Path(__file__).resolve().parent

def read(name):return json.loads((HERE/name).read_text())
def pair(x):return '/'.join(map(str,x))
main=[];steps=[];prop=[];cases=[];marginal=[];elig=[];ci=[];interaction=[];direction=[]
for ds in ('sparc','cosql'):
    d=read(f'result_{ds}.json');rows=read(f'paired_{ds}.json');plan=read(f'plan_{ds}.json')
    elig.append(f"{ds} {plan['eligible']} 段合格，抽取 {len(plan['panel'])} 段")
    pairs={p['did']:p['pair'] for p in plan['panel']}
    rng=random.Random(510)
    for a in ('hybrid','gated'):
        dlg=[(len(rs),sum(int(r['labels'][a]['ts'])-int(r['labels']['control']['ts']) for r in rs)) for did in pairs for rs in [[r for r in rows if r['did']==did]]]
        draws=[]
        for _ in range(5000):
            sample=rng.choices(dlg,k=len(dlg))
            draws.append(100*sum(v for _,v in sample)/sum(n for n,_ in sample))
        draws.sort()
        ci.append(f"| {ds} | {a} | {100*sum(v for _,v in dlg)/sum(n for n,_ in dlg):+.2f} | [{draws[124]:+.2f}, {draws[4874]:+.2f}] |")
    previous={(r['did'],r['tid']):r for r in rows}
    effect=[tuple(int(r['labels'][a]['ts']) for a in ('control','reset','reverse','hybrid')) for r in rows if r['tid']]
    interaction.append(f"| {ds} | {sum(h-s-v+c for c,s,v,h in effect):+d} | {sum(c==s==v==0 and h==1 for c,s,v,h in effect)} | {sum(c==s==v==1 and h==0 for c,s,v,h in effect)} |")
    for j,name in enumerate(('主簇冗余槽','次簇槽')):
        outcomes=[(r['coverage']['hybrid'][pairs[r['did']][j]],r['coverage']['control'][pairs[r['did']][j]]) for r in rows if r['tid']]
        direction.append(f"| {ds} | {name} | {sum(a and not b for a,b in outcomes)}/{sum(b and not a for a,b in outcomes)} |")
    for arm,s in d['stats'].items():
        p=d['compare'].get(arm+'-control',{});v=s['all']
        main.append(f"| {ds} | {arm} | {pair(v['receivers'])} | {pair(v['coverage'])} | {pair(v['qm'])} | {pair(p['IM-ts']) if p else '基准'} | {v['wrong_pairs']} | {v['entropy']:.3f} |")
        steps.append(f"| {ds} | {arm} | {pair(s['boundary']['qm'])} / {s['boundary']['n']} | {pair(s['later']['qm'])} / {s['later']['n']} |")
        for subset in ('boundary','later'):
            counts=Counter()
            for r in rows:
                if not r['tid'] or ((r['tid']==1)!=(subset=='boundary')):continue
                old=previous[r['did'],r['tid']-1]
                for k in pairs[r['did']]:
                    op=old['coverage']['control'][k];cp=r['coverage']['control'][k];ap=r['coverage'][arm][k]
                    counts['wrong']+=not op
                    counts['baseline_run']+=not op and not cp
                    counts['arm_run']+=not old['coverage'][arm][k] and not ap
                    counts['win']+=not op and not cp and ap;counts['loss']+=not op and cp and not ap
            prop.append(f"| {ds} | {arm} | {subset} | {counts['wrong']} | {counts['win']}/{counts['loss']} | {counts['baseline_run']}/{counts['arm_run']} |")
    for r in rows:
        if r['labels']['hybrid']['ts']!=r['labels']['control']['ts']:
            cases.append(f"| {ds} | {r['db']} | {r['did']} | {r['tid']+1} | {int(r['labels']['control']['ts'])} → {int(r['labels']['hybrid']['ts'])} |")
    for a in ['control-archive','hybrid-reset','hybrid-swap']:
        m=d['compare'][a];marginal.append(f"| {ds} | {a} | {pair(m['QM-ts'])} | {pair(m['IM-ts'])} |")
lines=['# e510 双向分配与完整后缀验证','','；'.join(elig)+'。参考 PROTOCOL.md。所有对照在同一批对话上使用冻结 e422 选择器。逐轮和整段以配对赢/输计。熵采用自然对数。','',
'| 数据 | 方案 | 两个接收槽 TS | 七槽覆盖 | QM-TS | IM-TS | 同错同簇对数 | 平均执行簇熵 |','|---|---|---:|---:|---:|---:|---:|---:|',*main,'','## 双向处理的增量','','以逐轮 TS 的 hybrid − reset − reverse + control 计算交互项。独有救回/破坏指 control、reset、reverse 三臂均错或均对而 hybrid 翻转。','','| 数据 | 交互项（轮） | 独有救回 | 独有破坏 |','|---|---:|---:|---:|',*interaction,'','| 数据 | 接收槽 | hybrid 相对 control 赢/输 |','|---|---|---:|',*direction,'','## 直接比较','','| 数据 | 比较 | QM-TS | IM-TS |','|---|---|---:|---:|',*marginal,'','## 干预边界及后续轮','','| 数据 | 方案 | 第二轮赢输 / 轮数 | 后续赢输 / 轮数 |','|---|---|---:|---:|',*steps,'','## 按接收槽前轮状态复核','','前轮错误按独立臂事后分层。连续两轮皆错按各自分支的实际 TS 计数，同段多个转移可重复计入。首问使用原生独立槽输出标签，衡量干预前轨迹。','','| 数据 | 方案 | 位置 | 独立臂前轮错的槽次 | 在这些槽次本轮赢/输 | 连错对数（独立/本臂） |','|---|---|---|---:|---:|---:|',*prop,'','## 面板内 QM 净百分点和按对话重抽样的描述性区间','','| 数据 | 方案 | 净百分点 | 95% 区间 |','|---|---|---:|---:|',*ci,'','## 混合方案的提交翻转','','| 数据 | 库 | 对话 | 轮次（从 1 起） | TS 变化 |','|---|---|---|---:|---|',*cases]
(HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
