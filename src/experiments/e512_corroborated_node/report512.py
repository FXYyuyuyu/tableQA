"""Replicated gains, baseline risk, coverage and dispersion at dialogue level."""
import json
import random
from collections import defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text())
def pair(observations):
    obs=list(observations)
    return [sum(a and not b for a,b in obs),sum(b and not a for a,b in obs)]
def fmt(z):return '/'.join(map(str,z))
def stats(rows,arm):
    ds=defaultdict(list)
    for r in rows:ds[r['did']].append(r)
    turns=[(r['labels'][arm]['ts'],r['labels']['control']['ts']) for r in rows]
    dialogs=[(all(r['labels'][arm]['ts'] for r in g),all(r['labels']['control']['ts'] for r in g)) for g in ds.values()]
    contributions=[(len(g),sum(int(r['labels'][arm]['ts'])-int(r['labels']['control']['ts']) for r in g)) for g in ds.values()]
    net=sum(y for _,y in contributions)
    rng=random.Random(512)
    draws=[]
    for _ in range(5000):
        t=rng.choices(contributions,k=len(contributions))
        draws.append(100*sum(x[1] for x in t)/sum(x[0] for x in t))
    draws.sort()
    return dict(qm=pair(turns),im=pair(dialogs),net=net,disp=[sum(y>0 for _,y in contributions),sum(y<0 for _,y in contributions)],without_best=net-max(0,max(y for _,y in contributions)),ci=[round(draws[124],2),round(draws[4874],2)])
main=[];temporal=[];holdout=[];cases=[];prior=[];attribution=[];bydb=[]
for ds in ('sparc','cosql'):
    p=read(HERE/f'plan_{ds}.json');idx={r['did']:r['pair'][0] for r in p}
    results=read(HERE/f'result_{ds}.json')
    rows=read(HERE/f'paired_{ds}.json')
    previous={(r['did'],r['tid']):r for r in rows}
    assert len(p)==len(idx)==len({r['did'] for r in rows})==48
    for arm in ['reverse','backed']:
        st=stats(rows,arm);assert st['qm']==results[arm+'-control']['metrics']['QM-ts']
        n=48 if arm=='reverse' else len(results['activated'])
        main.append(f"| {ds} | {arm} | {n}/48 | {fmt(st['qm'])} | {fmt(st['im'])} | {fmt(st['disp'])} | {st['without_best']:+d} | {st['ci']} |")
        won=[r for r in rows if r['tid'] and r['coverage'][arm][idx[r['did']]] and not r['coverage']['control'][idx[r['did']]]]
        lost=[r for r in rows if r['tid'] and not r['coverage'][arm][idx[r['did']]] and r['coverage']['control'][idx[r['did']]]]
        attribution.append(f"| {ds} | {arm} | {len(won)} | {sum(r['labels']['control']['ts'] for r in won)} | {sum(not r['labels']['control']['ts'] and r['labels'][arm]['ts'] for r in won)} | {len(lost)} | {sum(r['labels']['control']['ts'] and not r['labels'][arm]['ts'] for r in lost)} |")
        for name,sel in [('第二问',[r for r in rows if r['tid']==1]),('后续',[r for r in rows if r['tid']>1])]:
            slot=pair((r['coverage'][arm][idx[r['did']]],r['coverage']['control'][idx[r['did']]]) for r in sel)
            coverage=pair((any(r['coverage'][arm]),any(r['coverage']['control'])) for r in sel)
            runs=[sum(not r['coverage'][a][idx[r['did']]] and not previous[r['did'],r['tid']-1]['coverage'][a][idx[r['did']]] for r in sel) for a in ['control',arm]]
            qm=pair((r['labels'][arm]['ts'],r['labels']['control']['ts']) for r in sel)
            temporal.append(f"| {ds} | {arm} | {name} | {len(sel)} | {fmt(qm)} | {fmt(slot)} | {fmt(coverage)} | {fmt(runs)} |")
    db_effects=defaultdict(int)
    for r in rows:
        db_effects[r['db']]+=int(r['labels']['reverse']['ts'])-int(r['labels']['control']['ts'])
    bydb.append(f"| {ds} | {len(db_effects)} | {sum(x>0 for x in db_effects.values())}/{sum(x<0 for x in db_effects.values())} | {sum(db_effects.values())-max(0,max(db_effects.values())):+d} | {db_effects.get('movie_1',0):+d} |")
    older=read(next(HERE.parent.glob(f'e511*/paired_{ds}.json')))
    assert {r['did'] for r in rows}.isdisjoint(r['did'] for r in older)
    for label,rset in [('e511',older),('e512',rows),('两次复验合计',older+rows)]:
        s=stats(rset,'reverse')
        holdout.append(f"| {ds} | {label} | {fmt(s['qm'])} | {fmt(s['im'])} | {fmt(s['disp'])} | {s['without_best']:+d} |")
    for r in rows:
        c=r['labels']['control']['ts'];y=r['labels']['reverse']['ts']
        if c!=y:cases.append(f"| {ds} | {r['db']} | {r['did']} | {r['tid']+1} | {int(c)} → {int(y)} | {'是' if r['did'] in results['activated'] else '否'} |")
    prior.append(f"{ds} 普通重生成相对归档 QM {fmt(results['control-archive']['metrics']['QM-ts'])}、IM {fmt(results['control-archive']['metrics']['IM-ts'])}")
lines=['# e512 扩大单向节点共享复验','','；'.join(prior)+'。使用训练镜像与 e422 选择器，发现面板和两批复验对话互斥，同库可能重复。reverse 为符合首问条件就共享；backed 还要求第二问六槽提供跨来源佐证。区间以整段为单位重抽样，分母包括首问。','','| 数据 | 方案 | 激活 | QM赢/输 | IM赢/输 | 净赢/净输对话数 | 去掉净赢最大一段后的净轮数 | QM净百分点95%描述区间 |','|---|---|---:|---:|---:|---:|---:|---|',*main,'','## 后缀诊断','','| 数据 | 方案 | 位置 | 轮数 | 提交赢/输 | 受体赢/输 | 覆盖增/损 | 受体连错对数（对照/干预） |','|---|---|---|---:|---:|---:|---:|---:|',*temporal,'','## 接收槽改对的去向','','| 数据 | 方案 | 受体改对 | 其中提交本来正确 | 其中提交同步改对 | 受体改错 | 其中提交同步改错 |','|---|---|---:|---:|---:|---:|---:|',*attribution,'','## 同规则的两次独立复验','','合计排除用于选方向的 e510。按对话合并配对结果。','','| 数据 | 面板 | QM赢/输 | IM赢/输 | 净赢/净输对话数 | 去掉净赢最大一段后的净轮数 |','|---|---|---:|---:|---:|---:|',*holdout,'','## e512 数据库集中度（原规则）','','| 数据 | 数据库数 | 净赢/净输库数 | 排除收益最大库后的净轮数 | movie_1 净轮数 |','|---|---:|---:|---:|---:|',*bydb,'','## e512 逐轮改选','','| 数据 | 库 | 对话 | 轮（从1起） | 普通 → 共享 TS | 佐证门激活 |','|---|---|---:|---:|---:|---|',*cases]
(HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
