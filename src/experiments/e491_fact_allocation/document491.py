from analyze491 import HERE, CATS, read, compare, effects, analyze
import json


def wl(v):return '/'.join(map(str,v))
def table(names,rows):
    return '\n'.join(['| '+' | '.join(names)+' |','|'+'---|'*len(names),*['| '+' | '.join(map(str,r))+' |' for r in rows]])
def doc():
    datasets=('sparc','cosql')
    reports=[];expanded=[]
    for ds in datasets:
        analyze(ds)
        reports.append(read(HERE/f'report_{ds}.json'))
        rows=read(HERE/'expanded'/f'paired_{ds}.json')
        old=read(HERE/f'paired_{ds}.json')
        assert len(rows)==len(old)
        for x,y in zip(old,rows):
            assert (x['did'],x['tid'])==(y['did'],y['tid'])
            assert all(x['ts'][a]==y['ts'][a] for a in ('archive','direct','facts','both','public'))
        out={}
        for group,subset in [('all',[r for r in rows if r['gate']]),('initial',[r for r,o in zip(rows,old) if o['panel']]),
                             ('rest',[r for r,o in zip(rows,old) if r['gate'] and not o['panel']])]:
            out[group]={c:{b:dict(slot=compare(subset,c,b,'aux'),turn=compare(subset,c,b)) for b in ('facts','own_'+c)} for c in CATS}
        out['full']={c:{b:effects(rows,c,b) for b in ('facts','own_'+c,'archive')} for c in CATS}
        (HERE/'expanded'/f'report_{ds}.json').write_text(json.dumps(out,indent=2)+'\n')
        expanded.append(out)
    sections=['# e491 全轮次辅助候选与条件投票',
        '在 SParC 的 420 段、1,233 轮以及 CoSQL 的 600 段、2,058 轮评估 Qwen3-8B 非思考辅助槽。首问缺少上一轮提交，三个输入共用问句直答。其余轮统一用完整问句前缀、相同模式说明、端口和 640 token 输出上限。修复后用冻结 TS 评测，解析失败计错。缓存清单按对话和轮次索引真实请求，问句直答不依赖任何公开提交。',
        '## 槽位准确数']
    names=['样本','轮数','直答正确','公共 SQL 正确','加事实正确','事实相对 SQL 赢/输','差值 pp [按库配对 95% 区间]']
    rows=[]
    for ds,r in zip(datasets,reports):
        for name in ('all','follow','gate','other_db'):
            v=r['slots'][name];c=v['correct'];ci=v['fact_ci_pp'];delta=100*(c['facts']-c['public'])/v['n']
            rows.append([ds+' '+name,v['n'],c['direct'],c['public'],c['facts'],wl(v['facts_public']),f'{delta:+.2f} [{ci[0]:.2f}, {ci[1]:.2f}]'])
    sections.extend([table(names,rows),'all 为全轮，follow 为追问，gate 为触发追问，other_db 为排除 e490 对应面板数据库后的追问。区间以数据库为单位重采样 4,000 次。'])
    rows=[];titles={'direct':'触发时追加一张直答票','direct_all':'所有轮追加直答','public':'追加公共 SQL 槽（共同前缀）','facts':'追加事实槽（共同前缀）',
        'closed_public':'追加公共 SQL 槽（闭环）','closed_facts':'追加事实槽（闭环）','swap_direct':'选择时以直答替换 P4','swap_facts':'选择时以事实槽替换 P4',
        'both':'同时追加直答与事实两票','agree_facts':'两槽一致且异于原提交才加两票'}
    for k,n in titles.items():
        rows.append([n,*[wl(r['comparisons'][k+'-archive']['qm'])+' · '+wl(r['comparisons'][k+'-archive']['im']) for r in reports]])
    for k,n in [('closed_facts-closed_public','闭环事实 vs. 同预算闭环 SQL'),('agree_facts-agree_public','双槽一致策略，事实 vs. SQL')]:
        rows.append([n,*[wl(r['comparisons'][k]['qm'])+' · '+wl(r['comparisons'][k]['im']) for r in reports]])
    sections+=['## 最终提交',table(['相对独立七链，另注者除外','SParC QM · IM 赢/输','CoSQL QM · IM 赢/输'],rows),
        '触发门在当轮只读独立七槽的原库执行簇，票差至多一且次簇至少两票，或空簇居首。追加单槽的实际调用预算为七加一，非触发轮七次。加两票在触发时需九次。P4 替换只检验选择效应，仍依赖原生轨迹。闭环两臂维护各自真实公开提交，在下次触发时按自己的上一轮提交重新生成。']
    sections.append('触发时只追加问句直答，SParC 和 CoSQL 平均每轮分别为 7.106 和 7.096 个生成槽。相对七链救回的 2/3 个追问全部已被原池覆盖。排除 e490 面板涉及的数据库后，该策略相对七链的逐轮 / 整段赢输分别是 SParC 2/1 · 2/0、CoSQL 2/2 · 1/0。两个训练镜像的累计净增均只有一问。')
    rows=[]
    for ds,r in zip(datasets,reports):
        v=r['landing']
        rows.append([ds,v['improved'],v['already'],v['harvested'],v['missed'],wl([r['slots']['follow']['new'][a] for a in ('direct','public','facts')])])
    sections.extend([table(['数据集','触发轮事实槽由错变对','SQL 臂提交已对','提交随之翻正','提交仍错','全追问单槽新增七链外覆盖 直答/SQL/事实'],rows)])
    sections+=['## 组件拆分','全部触发轮各生成四类组件。每类都与相同格式的单一公开 SQL 组件重述、以及执行事实臂配对。四个供体沿用 e490 各数据集冻结的核心槽，至少三槽相同的子句列为共识，其余作为备选。投影含 DISTINCT，排序含 LIMIT/OFFSET，谓词臂取 WHERE。初始各 96 轮，扩展集分别 35/101 轮。没有在各数据集挑选最佳阈值。']
    rows=[]
    for c in CATS:
        for b,label in [('facts','执行事实'),('own_'+c,'同格式单源')]:
            vals=[]
            for v in expanded:
                t=v['all'][c][b];f=v['full'][c][b]
                vals.extend([wl(t['slot']),wl(f['qm'])+' · '+wl(f['im']),wl(v['rest'][c][b]['turn'])])
            rows.append([c+' vs '+label,*vals])
    sections.append(table(['组件与对照','S 槽位','S 提交 QM · IM','S 扩展轮提交','C 槽位','C 提交 QM · IM','C 扩展轮提交'],rows))
    sections+=['## 复现','在项目根目录设置 PYTHONPATH=src:. ，用 CoE-SQL 环境依次运行 generate491.py DATASET、score491.py DATASET、closed491.py DATASET。扩展组件实验给前两个脚本追加 --expanded。两个数据集完成后运行 document491.py 汇总。单槽与组件回放共用冻结七链公开锚点；公共 SQL 和事实的系统主比较另报闭环结果。均为训练镜像。','[协议](PROTOCOL.md) · [SParC 全量](report_sparc.json) · [CoSQL 全量](report_cosql.json) · [SParC 组件](expanded/report_sparc.json) · [CoSQL 组件](expanded/report_cosql.json) · [SParC 缓存索引](outputs_sparc.json) · [CoSQL 缓存索引](outputs_cosql.json)']
    (HERE/'RESULTS.md').write_text('\n\n'.join(sections)+'\n')


if __name__=='__main__':doc()
