import json,math
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD=next(HERE.parent.glob('e510_*'))
def read(p):return json.loads(p.read_text())
def fmt(pair):return '/'.join(map(str,pair))
def exact(w,l):
    return min(1,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
rows=[];slices=[];errors=[];cases=[]
for ds in ('sparc','cosql'):
    d=read(HERE/f'result_{ds}.json')
    old=read(OLD/f'result_{ds}.json')
    pair=read(HERE/f'paired_{ds}.json');lookup={(r['did'],r['tid']):r for r in pair}
    h={r['did']:r['pair'][0] for r in read(HERE/f'plan_{ds}.json')}
    assert len({r['did'] for r in pair})==len(h)==24
    for cohort,m in [('发现',old['compare']['reverse-control']),('复验',d['reverse-control']['metrics'])]:
        rows.append(f"| {ds} | {cohort} | {fmt(m['QM-ts'])} | {fmt(m['IM-ts'])} | {exact(*m['QM-ts']):.3f} |")
    for label in ('second','later'):
        a=d[label]
        slices.append(f"| {ds} | {label} | {a['n']} | {fmt(a['slot'])} | {fmt(a['qm'])} |")
        c=Counter()
        for r in pair:
            t=r['tid']
            if not t or (t==1)!=(label=='second'):continue
            k=h[r['did']];p=lookup[r['did'],t-1];b=r['coverage']['control'];v=r['coverage']['reverse']
            for name in ('control','reverse'):
                c[name]+=not p['coverage'][name][k] and not r['coverage'][name][k]
            c['gain']+=any(v) and not any(b);c['loss']+=any(b) and not any(v)
        errors.append(f"| {ds} | {label} | {c['control']} | {c['reverse']} | {c['gain']}/{c['loss']} |")
    for r in pair:
        x,y=[r['labels'][a]['ts'] for a in ('control','reverse')]
        if x!=y:cases.append(f"| {ds} | {r['db']} | {r['did']} | {r['tid']+1} | {int(x)} → {int(y)} |")
lines=['# e511 少数节点进入冗余多数槽的复验','','每个数据集留出 24 段新的训练对话。首问只干预一次，后续持续使用处理后轨迹。两臂使用同一 e422 提交器。发现和复验不共用对话，数据库可能重叠。QM 的精确符号检验为逐轮描述，不校正同一对话内的相关性。','','| 数据 | 面板 | QM 赢/输 | IM 赢/输 | QM 双侧 p |','|---|---|---:|---:|---:|',*rows,'','| 数据 | 位置 | 轮数 | 受体槽赢/输 | 最终提交赢/输 |','|---|---|---:|---:|---:|',*slices,'','| 数据 | 位置 | 独立臂连续两轮错 | 共享臂连续两轮错 | 七槽覆盖增/损 |','|---|---|---:|---:|---:|',*errors,'','## 发生提交翻转的复验对话','','| 数据 | 库 | 对话 | 第几轮 | TS |','|---|---|---|---:|---|',*cases]
(HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
rs=read(HERE/'paired_cosql.json')
v=[r for r in rs if r['did']!='474']
ab=[(r['labels']['reverse']['ts'],r['labels']['control']['ts']) for r in v]
assert (sum(a and not b for a,b in ab),sum(b and not a for a,b in ab))==(1,1)
with (HERE/'RESULTS.md').open('a') as f:
    f.write('\nCoSQL movie_1 对话 474 在第二至第四轮分别追加年份、导演和评分，正确槽数每轮从 2 增至 3。首轮和第五轮两臂均错。移除该对话后，复验其余 23 段逐轮为 1 赢 1 输。唯一新增七槽覆盖发生于 cre_Theme_park 对话 305 的第二问，两臂最终提交均错。两集普通重生成对照相对归档逐轮与整段均为 0 赢 0 输。\n')
