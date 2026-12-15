"""Update only the three scale sections. Other seven-chain experiments retain their labels."""
from report import H,read
docs=H.parents[2]/'docs/paper'
results=read(H/'results.json')
table=(H/'RESULTS.md').read_text().split('| 数据集',1)[1].split('\n\n',1)[0]
table='| 数据集'+table
stats=[]
rows=[]
eng=[]
for ds,name in [('sparc','SParC'),('cosql','CoSQL')]:
    contrast=[]
    gains=[]
    for m in ('4','8','14'):
        data=results[ds][m]
        v=data['pub'+m]
        a=data['vs_six'+m]['im']
        gains.append(f"{a['net']:+d}")
        if m!='8':
            f=data['vs_pub8']['im']
            lo,hi=f['ci95']
            contrast.append(f"{m}B 的 IM-TS 变化为 {f['pp']:+.2f} [{lo:.2f}, {hi:.2f}] 个百分点")
        if m=='4':
            if rows:rows.append(r'\midrule')
            start=r'\multirow{3}{*}{'+name+'}'
        else:start=''
        rows.append(start+f" & Qwen3-{m}B & {v['qm'][2]:.2f} & {v['im'][2]:.2f} & {v['coverage']:.2f}"+r'\\')
    stats.append(name+' 上，相对按需 8B，'+'，'.join(contrast)+'。相对各自的六独立链，4B、8B、14B 整段净变化分别为 '+'、'.join(gains)+' 段。')
    eng.append(f"{', '.join(gains[:-1])}, and {gains[-1]} on {name}")
protocol='每个规模的六条私有链使用各自的预测历史。仅当追问中排名前二的执行簇均非空、各至少两票且相差至多一票时，调用同规模的公共改写链。该链读取前轮最终提交与当轮竞争证据，生成的 SQL 作为一票参与统一选择。平均调用按每轮逻辑请求数计算。'
path=docs/'补充实验_历史与规模对照.md'
s=path.read_text().replace('基座规模对照与主表共用 e422 的生成端解析流程。','基座规模对照采用按需公共仲裁，其余历史对照保留原实验配置。')
link='[完整配对结果与复现记录](../../src/experiments/e552_scale/RESULTS.md)'
block='\n\n'.join(['**基座规模。** '+protocol+' 私有候选沿用同规模归档。8B 按请求指纹复核，4B 与 14B 重新生成公共候选，三组均逐轮校验公共历史。',table,*stats,link])
path.write_text(s[:s.index('**基座规模。**')]+block+'\n\n'+s[s.index('**解析敏感性。**'):])
path=docs/'引言与相关工作_11-9修订.md'
s=path.read_text()
path.write_text(s[:s.index('**表 C.1　',s.index('### C.1 实验协议'))]+'**表 C.1　六条独立链与按需公共仲裁的基座规模对照（%）。** '+protocol+'\n\n'+table+'\n\n'+s[s.index('### C.2 固定选择器'):])
path=docs/'main.tex'
s=path.read_text()
start=s.index(r'\label{tab:scale}')
begin=s.rindex(r'\caption{',0,start)
s=s[:begin]+r'\caption{On-demand arbitration across Qwen3 backbones (development sets, \%).}'+'\n'+s[start:]
start=s.index(r'\label{tab:scale}')
s=s[:s.index(r'\multirow',start)]+'\n'.join(rows)+'\n'+s[s.index(r'\bottomrule',start):]
begin=s.index(r'Table~\ref{tab:scale} reports')
end=s.index(r'\subsection{Ablation Study}',begin)
todo=s[begin:end].partition(r'\todo{')[2].strip()
text=(r'Table~\ref{tab:scale} reports the six private chains with on-demand arbitration. Each configuration uses the same backbone for the private chains and the arbiter. We invoke the arbiter on follow-ups when the two leading execution clusters both return nonempty results, each has at least two votes, and the margin is at most one vote. The arbiter reads the previous submission and current evidence, and its SQL contributes one vote. Relative to six independent chains, the net changes in fully correct dialogues at 4B, 8B, and 14B are '+ ' and '.join(eng)+', respectively. The 8B and 14B systems tie on SParC IM-TS. On CoSQL, 14B answers more individual questions correctly but completes four fewer dialogues than 8B. The gain from arbitration varies with the backbone. We used these development sets for method development.')
if todo:todo='Add a separately verified direct-prompting baseline for each backbone.}'
path.write_text(s[:begin]+text+(' '+r'\todo{'+todo if todo else '')+'\n\n'+s[end:])
