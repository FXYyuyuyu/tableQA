import json
from collections import Counter
from pathlib import Path
H=Path(__file__).resolve().parent
def read(f):return json.loads((H/f).read_text())
def table(head,rows):return '\n'.join('| '+' | '.join(map(str,x))+' |' for x in [head,['---']*len(head),*rows])
def total(s,k):return sum(x[k] for x in s)
def flips(a,b):return f'{sum(y and not x for x,y in zip(a,b))}/{sum(x and not y for x,y in zip(a,b))}'
def compare(r,a,b,key):
    return flips([x[a][key] for x in r],[x[b][key] for x in r])
def main():
    data=read('paired_scores.json');out=['# e515 把历史答案表示为可查询的状态',
    'Qwen3-8B、贪心生成。主试验每轮七次调用，使用原六个裸关系槽和一个实验槽；同一槽的所有处理都绑定该槽同一条预测名单 SQL。原库执行值与类型来源分开。四实例评测中，每个实例重新计算该实例的名单；只把原库的值展示给模型。SQL 里硬编码原库 ID 不会获得额外宽容。对话前缀和数据库生成机制沿用 e513/e514。新组合加上超出操作语法的题各 12 道，复用 12 个历史前缀，每道金标在四库均由 Python 从成员和事件行独立复算当前操作。']
    titles={'bare':'裸关系','typed':'＋键类型与主外键','join':'＋成员连接示例','state':'＋结构化历史','values':'＋预测 ID 值','array':'JSON 数组参数','stage':'先选模式再写 SQL','operator':'自由 JSON 计划','schema':'约束 JSON 计划','all_operator':'七槽自由 JSON','all_schema':'七槽约束 JSON'}
    for tier,title in [('previous','已有 56 题'),('new_combo','新操作组合 12 题'),('outside','超出操作语法 12 题')]:
        rows=[];base=[x for x in data if x['tier']==tier and x['arm']=='bare']
        for a,desc in titles.items():
            s=[x for x in data if x['tier']==tier and x['arm']==a]
            assert [x['family'] for x in s]==[x['family'] for x in base]
            rows.append([desc,total(s,'oracle_op'),total(s,'slot'),total(s,'y'),flips([x['y'] for x in base],[x['y'] for x in s]),total(s,'im'),total(s,'cov'),flips([x['cov'] for x in base],[x['cov'] for x in s]),f"{total(s,'entropy')/len(s):.2f}",total(s,'same_wrong')])
        out += ['## '+title, table(['生成表示','给对名单时操作正确','实测单槽','七票提交','对裸关系赢/输','整段','覆盖','覆盖赢/输','原库平均簇熵','同错同簇对'],rows)]
    out+=['实测单槽始终指槽 1。给对名单是仅用于评分的诊断：保留实际生成的操作及当时看到的预测 ID，只更换运行时的名单。大多数行只改一槽，最后两行同时改七槽。所有方法改变的当轮候选都可能丢失原独有 SQL。原库簇熵包含执行失败类，同错同簇对只计可执行错误。JSON 数组同时改变数据接口和绑定写法，不能单独识别“展示值”的效应；判断值的增量请比较相邻的结构化历史和预测 ID 值两行。']
    rows=[]
    for a in ('bare','values','stage','operator','schema','all_schema'):
        s=[x for x in data if x['tier']=='previous' and x['arm']==a]
        rows.append([titles[a],total(s,'y'),total(s,'checked'),total(s,'cross'),flips([x['checked'] for x in s],[x['cross'] for x in s]),total(s,'cov'),total(s,'cross_cov')])
    out+=['## 同池核验与跨链组合',table(['生成表示','普通投票','仅私有核验','加跨链','跨链对同池核验赢/输','原覆盖','加跨链覆盖'],rows),
          '前 56 题复用 e514 的手写可执行语义探针。私有核验通过就选原池，全部失败时才允许已通过检查的操作和另一条经过核验的名单组合。该步骤零新增模型调用。']
    amounts=[]
    for tier in ('previous','new_combo','outside'):
        for a in ('all_operator','all_schema'):
            s=[x for x in data if x['tier']==tier and x['arm']==a]
            cnt=Counter(m for x in s for m in x['modes'])
            amounts.append([tier,titles[a],cnt['PLAN'],cnt['RAW'],cnt['invalid'],f"{sum(x['tokens'] for x in s)/len(s):.1f}"])
    out+=['## 操作编译与回退',table(['面板','解码','编译成功','主动 RAW','无效后回退','槽 1 平均生成 tokens'],amounts),
          '操作语法针对单实体表、单事件表。模型生成范围、粒度、存在条件、年份、按序输出字段。编译器实现 SQL 的成员过滤、空活动、计数和求和；排序截断或更复杂条件须自由 SQL 回退。受约束的版本仅改变 JSON Schema 解码，编译与备用 SQL 规则相同。']
    rows=[];dual=read('dual.json')
    for a in ('compiled','raw','dual'):
        s=[x for x in dual if x['arm']==a]
        rows.append([a,total(s,'y'),total(s,'checked'),total(s,'cross'),total(s,'active_cov'),total(s,'stored_cov')])
    out += ['## 同一响应中的操作计划和备用 SQL',table(['使用方式','普通投票','私有核验','加跨链','投票池覆盖','存储池覆盖'],rows),f"同槽至多一票。若自由 SQL 的操作通过而计划失败则采用备用 SQL；实际切换 {total(s,'switched')} 次。存储池同时保留两种本轮解，与原始裸关系槽的历史归档是不同的对照。"]
    nr=[];ir=[]
    for ds in ('sparc','cosql'):
        b=read(f'natural_{ds}.json');r=b['rows']
        for a in ('archive','bare','join','typed_values','stage'):
            nr.append([ds,b['eligible'],len(r),a,*[sum(x[a][k] for x in r) for k in ('slot','y','cov')],compare(r,'bare',a,'y')])
        for split in ('dev','train'):
            b=read(f'id_{split}_{ds}.json');r=b['rows']
            ir.append([ds,split,b['eligible'],len(r),*[sum(x[a]['y'] for x in r) for a in ('archive','display','identity')],compare(r,'display','identity','y'),compare(r,'display','identity','slot'),compare(r,'display','identity','cov')])
    out+=['## 两个自然基准',table(['数据','符合入口轮数','抽样段','处理','单槽 TS','七票 TS','覆盖','对裸关系提交赢/输'],nr),
          '仅选择带回指词且上一公开提交为可溯源单列、可执行的自然 dev 追问。原生成槽替换为实验槽，其余六槽固定，选择均为七槽原库执行投票；archive 为七个原生成槽的同选择器对照。每段只抽一轮。TS 沿用项目测试套件；这些计数不代表全 dev。',
          table(['数据','切分','符合扩列轮数','实测段','原生七票','显示值','显示值＋实体键','加键提交赢/输','加键单槽赢/输','加键覆盖赢/输'],ir),
          '实体键扩列仅在单表逐行投影且确认原库显示值多重集不变时运行。dev 仅在上述已看面板内；train 使用冻结规则独立抽样。比较对照均展示值、来源和相同问句，只在处理臂另给行身份及配对样例。原生归档使用既有链提示，不能将其与实验槽的全部差异单独归因于状态格式。',
          '## 复现','在项目 CoE-SQL 环境设置 PYTHONPATH=src:.，依次运行 run515.py、constrained515.py、score515.py、dual515.py。natural515.py 接受 sparc 或 cosql；identity515.py 另带 dev 或 train。最后运行 report515.py。缓存记录原始响应和 token 数，逐题 SQL 与模式在各面板 JSON，指标在 paired_scores.json。']
    ent=read('entities.json')
    er=[]
    for label,tier in [('旧题','previous'),('新组合','new_combo'),('语法外','outside'),('新领域','unseen')]:
        for a in ('bare','join','entity','three_entity'):
            s=[x for x in ent if x['arm']==a and ((x['panel']=='unseen') if tier=='unseen' else x['panel']!='unseen' and x['tier']==tier)]
            er.append([label,len(s),a,*[total(s,k) for k in ('slot','y','cov')],*[total(s,k) if k in s[0] else '—' for k in ('checked','cross')]])
    out+=['## 编译为实体行视图',
          '与同一预测 ID 名单绑定的整行实体视图由数据库构造。模型可以直接在其中投影和聚合。bare、join、entity、three_entity 分别指裸名单、单槽连接模板、单槽实体视图、前三槽实体视图。新领域为 orchards、makerspaces、shelters，各四题；提前固定三种接口，未运行完整前六轮，末题以已有预测名单为历史输入，其余历史输入均为问句。没有对新领域报告整段准确率。',
          table(['面板','题','表示','单槽','提交','覆盖','同池仅核验','加跨链'],er)]
    sc=read('scalar.json');se=[]
    for src in ('checked','cross'):
        for a in ('relation','number','number_value'):
            s=[x for x in sc if x['kind']=='dependent' and x['source']==src and x['arm']==a];g=[x for x in s if x['gate']]
            se.append([src,a,total(s,'y'),total(s,'cov'),total(g,'y'),total(g,'passes')])
    out+=['## 单个计数的第八轮表示',
          '36 个依赖追问中九个满足计数接口。表基线、绑定参数、参数加原库数值使用同一公开来源，均按七条操作在该来源上的投票选答案。门外保留表基线。测试世界总是重新执行上一轮预测 SQL。下表最后一列为 63 条触发操作在替换输入数字后仍通过测试的条数。36 个新话题对照均未进入计数门。',
          table(['上轮来源','当轮接口','依赖提交 /36','覆盖 /36','计数提交 /9','合格操作 /63'],se)]
    new=read('scalar_new.json');nr=[]
    for label in ('old','new'):
        for a in ('relation','typed_table','number','number_value'):
            s=[x for x in new if (x['panel']=='unseen')==(label=='new') and x['arm']==a]
            if s:nr.append([label,a,len(s),total(s,'y'),total(s,'cov'),total(s,'passes')])
    out+=['九个新变换（每个领域计数前缀各对应倍数、差值、奇偶三种末题）另设类型化结果表对照，直接说明一行一列和标量读取方式。旧题三种替换数字的 typed_table 测试与上表两种替换数字的探针口径不同。新面板每条操作都必须在 0、3、8 上得到相符结果才算通过。',
          table(['面板','表示','题','提交','覆盖','合格操作'],nr)]
    scope=read('scalar_scope.json')
    out+=['自然基准中的入口审计用可观察的上轮单 COUNT 投影及当前显式数值回指词估计可触发性。该规则可能漏掉隐式数值回指。下表的先前预测 COUNT 是语法检查，未在此步复核结果形状。',
          table(['数据','切分','追问','上轮单 COUNT','显式数值回指词','两条件都满足'],[[x['ds'],x['split'],x['followups'],x['previous_count'],x['explicit_numeric_cue'],len(x['hits'])] for x in scope]),
          '扩展复现使用 entity515.py、scalar515.py、scalartest515.py 和 scalar_scope515.py，完成后运行 report515.py。']
    (H/'RESULTS.md').write_text('\n\n'.join(out)+'\n')
if __name__=='__main__':main()
