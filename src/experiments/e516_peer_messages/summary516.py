from common516 import HERE,read
def pair(rows,a,b,k):
    return '%d/%d'%(sum(r[b][k] and not r[a][k] for r in rows),sum(r[a][k] and not r[b][k] for r in rows))
lines=['# e516 自然追问的共享与压缩','', '四槽是从七链归档中选取。共享历史的供体仍由七链产生。交互项使用对话配对 bootstrap 95% 区间。','', '|数据|指标|七独立|七共享|四独立|四共享|交互 pp [95% CI]|','|---|---|---:|---:|---:|---:|---|']
for ds,r in read(HERE/'compression.json').items():
    for metric,m in r['metrics'].items():
        lines.append('|%s|%s|%d|%d|%d|%d|%.2f [%.2f, %.2f]|'%(ds,metric,*m['scores'].values(),m['pp'],*m['interval']))
lines+=['','SParC 原先漏选的 88 题，用最高票簇与含正确候选的最强簇之间的票差计算，差≤1 的从 59 变为 53，19 题丢失正确候选。CoSQL 的 67 题从 38 变为 50，4 题丢失正确候选。分母始终包含失去覆盖的题。','', '8B 自然首个追问只交换一个历史节点，SParC 117 个受体改对/改错 28/8，提交 0/0，覆盖 2/2；CoSQL 69 个受体为 15/3，提交 1/0，覆盖 0/0。双受体先独立生成再按分歧发消息在两集 dev 均为 0/0。','', '## 固定 4B 历史和六条候选，仅重生成接收槽','','每集 12 段，同一轻量生成提示和预算，比较本链执行消息与其他链执行消息。表中为跨链相对本链的赢/输。4B 接收端在 CPU 上用动态 int8；8B 接收端使用本地服务。','', '|接收端|数据|槽位|提交|覆盖|','|---|---|---|---|---|']
for size in ['8b','4b']:
    p=HERE/f'forkscores_{size}.json'
    if not p.exists():continue
    for ds in ['sparc','cosql']:
        rr=[r for r in read(p) if r['ds']==ds]
        lines.append('|%s|%s|%s|%s|%s|'%(size,ds,*[pair(rr,'private','peer',k) for k in ('slot','y','cov')]))
(HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
