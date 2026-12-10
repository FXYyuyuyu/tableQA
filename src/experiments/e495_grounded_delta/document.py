"""Build the report from paired results and retain the denominators of each diagnostic."""
from pathlib import Path
import json
H=Path(__file__).resolve().parent
def read(name):return json.loads((H/name).read_text())
def cell(x):return ' · '.join('/'.join(map(str,x[m])) for m in ('qm','im'))
def table(h,rr):
    return ['| '+' | '.join(h)+' |','|'+'---|'*len(h)]+['| '+' | '.join(map(str,r))+' |' for r in rr]
def main():
    suites=[(s,d) for s in ('train','dev') for d in ('sparc','cosql')]
    datasets=lambda s,d:d+' '+s
    text=['# e495 新条件能否区分上轮解释','',
    '冻结七条私有历史。完整训练镜像 SParC 1,233 轮/420 段，CoSQL 2,058 轮/600 段；完整 dev 1,203 轮/422 段、1,007 轮/293 段。所有投票决定只读当前和过去的信息。TS 标签仅用于评分和事后归因。表中 QM · IM 表示相对指定对照的逐轮赢/输与整段赢/输。','',
    '## 事实可靠性与历史区分度','',
    '文本探针寻找当前问句新增的连续词组，匹配原库文本值；美国州名可用本机 ISO 3166-2 映射到州列中的真实缩写。跳过否定、选言和停用词。复用 e268 的每列至多 5,000 种文本值索引。候选须含可解析的顶层合取等值谓词。移除该谓词后在原库重新执行，输出改变才记作有效证据。金标核查允许同列等值或经外键、唯一对应的编码等值，并处理 SQLite 双引号字面值。该指标度量绑定是否对应金标条件，不代表整条查询正确。','',
    '对上轮两个执行簇的固定代表，利用两边可对齐的显示键、实际唯一性或可追踪的同表主键，分别与条件命中行取交集。额外允许有唯一连接路径的一跳外键。无法对齐、不可判定、超出查询行数上限时放弃。差异指条件作用后两个成员集合不同；单边命中指只有一侧非空，不能由此推出它是用户意图。','']
    rr=[];aa=[];ss=[];cc=[]
    for s,d in suites:
        k=s+'_'+d;p=read(k+'.json');n=read('novelty_'+k+'.json');l=read('lineage_'+k+'.json');diag=read('addressable_'+k+'.json')['stats'];num=read('number_'+k+'.json')
        a=n['stats']['material'];z=l['stats']
        rr.append([datasets(s,d),p['stats']['has_new_value'],f"{a['gold_direct_or_fk']} / {a['facts']}",n['stats'].get('observable_omission',{}).get('facts',0),z.get('checked',0),z.get('different',0),z.get('only_one',0)])
        aa.append([datasets(s,d)]+[diag.get(key,0) for key in ['covered_wrong','matched_word','verified_donor','also_in_wrong_submission','distinguishes_correct_candidate']])
        ss.append([datasets(s,d),cell(p['scores']['question']),cell(p['scores']['cross']),cell(n['scores']['cross']),cell(l['scores']),cell(num['scores']['cross'])])
        ch=read('children_'+k+'.json')
        cc.append([datasets(s,d),ch['stats'].get('with_donor_addressed',0),ch['stats'].get('with_donor_correct_effective',0),ch['stats'].get('with_donor_new_coverage',0),cell(ch['scores']['with_donor'])])
    text+=table(['集合','有新值的追问','金标匹配 / 有效条件条数','可测原提交漏条件数','可核验双历史轮','成员不同轮','仅一侧命中轮'],rr)
    text+=['','可测漏条件要求在原提交内有唯一可绑定的同表列，且将等值条件加入后结果发生变化。缺表、解析失败和无法比较单列等情况均无法确认；这些计数提供下界。','']
    text+=table(['集合','池有解却错选','含新增库值','有效供体含金标条件','错误提交已有同条件','能证实区分正确候选'],aa)
    text+=['','末列要求当前存在正确候选实际使用该条件、原提交没有同列/外键等价条件，且补入原提交后原库输出改变。各列按轮计，允许同轮有多个条件。','',
    'Florida 设计病例（SParC 训练 72）中，两个上轮解释各有四个学院，施加州条件后保留同一个学院，区分点仍是登记人数与记录数。CoSQL dev 对话 15 的 Joe Sharp 只在一个上轮集合里；这次非空侧恰好正确。CoSQL 训练的四个单边命中病例，两簇代表全部 TS 错误。排除条件加入前已有一侧为空的病例后，CoSQL 训练和 dev 各剩 2 个真正新增的单边命中，SParC 两组均为零。按这些证据只保留命中父簇的后代，或给它们软加权，四组最终 QM、IM 都没有翻转。','',
    '## 选择端及双历史子代','',
    '问题臂要求字面值在库中唯一绑定，交叉臂额外允许候选簇之外的链支持歧义绑定。竞争者真正执行该谓词且去除会改变结果；多个竞争簇同时合格时维持原提交。双向核验额外检查给原提交加入谓词的效果。外键编码臂允许将问句文本定位到唯一关联值，要求外簇见证和移除编码约束的执行差异。数字臂独立提取显式大小比较和阈值，要求原库数值列在两侧均有数据，且移除比较确实改变候选输出。','']
    text+=table(['集合','仅问句','加供体','双向核验','外键编码交叉','数值阈值交叉'],ss)
    text+=['','把新条件分别加到两个父查询的显示结果上，保持各自结果粒度；显式问数量时另取行数。只有双方子代执行一致、非空且双方结果都发生改变时才提交。一个子代正确只记为生成端可用。','']
    text+=table(['集合','有可执行子代','有效且正确子代所在轮','新增覆盖','最终提交'],cc)
    text+=['','## GPU 上的原生 P7 配对复验','',
    '每轮先取得其余六链输出。要求上轮有两种可执行解释且至少一条其他链有当前条件的执行见证。只共享最多八个可能绑定。三个分支保持 P7 自己的原生策略、示例和私有历史，分别不加提示、只给问句查库绑定、额外给其他链的消融执行见证及可用的上轮成员计数。门控不看当轮 P7 输出及标签。训练镜像每集取哈希序前 24 个，dev 覆盖全部触发轮。三臂使用本地 Qwen3-8B；每个替槽臂的单步选择按 6+1 槽计，实验的三个反事实各跑一次。该评估使用共同私有前缀，未滚动改写整段 P7 状态。','']
    rr=[];div=[]
    for k,r in read('summary.json').items():
        st=r['stats'];z=r['diversity'];n=r['n']
        rr.append([k,f"{n}/{r['eligible']}",' / '.join(str(st.get(a+'_correct',0)) for a in ('blind','first','both')),f"{st.get('slot_wins',0)}/{st.get('slot_losses',0)}",cell(r['scores']['incremental']),cell(r['scores']['both'])])
        div.append([k,st.get('blind_has',0),st.get('blind_missing',0),st.get('newly_adopted',0),' / '.join(str(z[a]['covered']) for a in ('blind','first','both')),' / '.join(str(z[a]['wrong_pairs']) for a in ('blind','first','both'))])
    text+=table(['集合','面板/合格','P7 对数，无/问句/交叉','交叉对问句 P7 赢/输','交叉对问句最终','交叉对原七链最终'],rr)
    text+=['','面板内多样性取实际替槽后的七个候选。覆盖是含 TS 正确候选的轮数，同错对是原库同一执行簇中两条 TS 均错的链对总数。','']
    text+=table(['集合','普通 P7 已有见证条件','普通 P7 可证漏条件','交叉后补入且生效','覆盖轮，无/问句/交叉','同错对，无/问句/交叉'],div)
    text+=['','## 复算入口','',
    'probe.py、lineage.py、novelty.py、threshold.py、children.py 与 addressable.py 分别保存新增绑定、双父成员核验、双向干预、比较阈值、局部子代与可救池归因。native.py、grade.py、dev_prep.py 和 dev_grade.py 负责生成和冻结选择，report.py 逐行核对 dev 提交基准后汇总，document.py 读取结果生成本报告。e494 的 Florida 案例参与了设计，dev 已用于前序研究，单例翻转不宜当作稳定收益。']
    (H/'RESULTS.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':main()
