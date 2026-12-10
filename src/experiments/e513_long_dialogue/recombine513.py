"""Exploratory late composition; reuse each generated list definition and terminal operation."""
from views513 import bind
from run513 import HERE,execute,select,grade
from build513 import DOMAINS
from collections import defaultdict
import json,re
read=lambda n:json.loads((HERE/n).read_text())
ds={(d['family'],d['condition']):d for d in read('dialogues.json')}
base={(r['family'],r['condition'],r['turn']-1):r for r in read('predictions.json') if r['arm']=='base'}
ids={x[0]:x[3] for x in DOMAINS}; out=[]
for v in read('views.json'):
    f,c=v['family'],v['condition']; d=ds[f,c];db=d['db'];g=d['turns'][-1]['gold']
    root=base[f,c,d['anchor']]['sqls']
    table=re.search(r'Back to the ([^:]+):',d['turns'][-1]['q']).group(1).replace(' ','_')
    # Begin with the native diagonal to preserve its priority on exact ties.
    arms={}
    for name,offsets in [('own',[0]),('rotate',[1]),('product',range(7))]:
        pairs=[(k,(k+j)%7) for j in offsets for k in range(7)]
        ss=[bind(v['body'][k],table,ids[db],root[l]) for k,l in pairs]
        rep=select(db,ss);flags=[grade(db,s,g) for s in ss]
        arms[name]=dict(y=rep is not None and flags[rep],coverage=any(flags),winning_pair=pairs[rep] if rep is not None else None)
    assert arms['own']['y']==v['private']['y']
    out.append(dict(family=f,condition=c,arms=arms))
(HERE/'recombination.json').write_text(json.dumps(out,indent=1))
lines=['# 事后探索：跨链重组名单定义与本轮操作','','匹配七个名单查询与七个末轮操作，沿用相同生成输出。轮换方案仅用偏移一格的七对，全组合执行 49 对，均按观测库执行多数票，四库评分。搜索范围增加，覆盖率不可直接当作提交提升。所有领域此前已用于分析。','','| 面板 | 条件 | 七对原配正确 | 七对轮换正确 | 49 对正确 | 49 对相对原配提交赢/输 | 覆盖增/损 |','|---|---|---:|---:|---:|---:|---:|']
for test in (False,True):
 for c in ('short','near','far'):
    rs=[r['arms'] for r in out if (r['family'].split('-')[0] in ('health','fieldwork'))==test and r['condition']==c]
    def wl(k):
        return f"{sum(r['product'][k] and not r['own'][k] for r in rs)}/{sum(r['own'][k] and not r['product'][k] for r in rs)}"
    lines.append(f"| {'原留出' if test else '先导'} | {c} | {sum(r['own']['y'] for r in rs)}/{len(rs)} | {sum(r['rotate']['y'] for r in rs)} | {sum(r['product']['y'] for r in rs)} | {wl('y')} | {wl('coverage')} |")
(HERE/'RECOMBINATION.md').write_text('\n'.join(lines)+'\n')
