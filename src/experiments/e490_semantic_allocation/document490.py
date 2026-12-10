"""Build the two-dataset results tables from the completed paired runs."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
DS=('sparc','cosql')


def load(prefix,ds):
    return json.loads((HERE/f'{prefix}_{ds}.json').read_text())


def render():
    def wl(x):
        return '/'.join(str(i) for i in x)
    def table(cols,rows):
        return '\n'.join(['| '+' | '.join(cols)+' |','|'+'---|'*len(cols),
                          *['| '+' | '.join(str(x) for x in r)+' |' for r in rows]])
    full=[load('full',d) for d in DS]
    prefix=[load('extra_report',d) for d in DS]
    audit=[load('audit',d) for d in DS]
    sections=['# e490 无 SQL 历史链、共享证据与按需调度',
              '两个训练镜像各按哈希抽取 32 个数据库，每库一段含追问的对话。核心四槽在本镜像其余库上依次按覆盖、同时出错对数和完全相同 SQL 对数选取，分别为 P1/P3/P5/P6 与 P3/P4/P5/P6。每段首问由四槽实际提交，后续轮四槽先各自沿私有历史生成。核心中若没有至少三票聚在同一个非空结果簇，调用辅助槽。各策略读取自己最近的公开提交和截至当前的问句。票型只用当轮可见信息。',
              '## 完整对话与预算']
    rows=[]
    for a,title in [('archive','原七链'),('core','仅四个核心'),('thin','按需加问句思考'),('thin_direct','按需加问句直答'),
                    ('plain','按需加三槽，第三槽读公共 SQL'),('one_fact','第三槽加执行事实'),
                    ('self_component','第三槽加事实及公共 SQL 的单源组件'),('one_component','第三槽加事实及四链组件'),('one_tag','第三槽加事实及操作标签'),
                    ('scheduled','按需加思考、组件、标签三槽')]:
        vals=[]
        for v in full:
            z=v['summary'][a];m=z['comparisons']['archive']
            vals.extend([z['calls'],wl(m[0])+' · '+wl(m[1])])
        rows.append([title,*vals])
    sections.append(table(['调度','SParC 调用','相对七链 QM · IM 赢/输','CoSQL 调用','相对七链 QM · IM 赢/输'],rows))
    sections.append('两集分别评估 '+ ' / '.join(str(v['rounds']) for v in full)+' 轮，触发 '+ ' / '.join(str(v['triggers']) for v in full)+' 轮。调用数按该策略单独执行时的候选解码槽次计算。消融共用完全相同的请求。账面省下的调用与 GPU 耗时、解码 token 不等价。')
    def compare(data,a,b):
        records=data['rows']
        dialogs={r['did'] for r in records}
        turns=[(r['ts'][a],r['ts'][b]) for r in records]
        whole=[tuple(all(r['ts'][k] for r in records if r['did']==did) for k in (a,b)) for did in dialogs]
        return ' · '.join(wl([sum(x>y for x,y in vs),sum(x<y for x,y in vs)]) for vs in (turns,whole))
    sections.append(table(['同预算完整轨迹对照','SParC QM · IM','CoSQL QM · IM'],[
        [label,*[compare(v,a,b) for v in full]] for a,b,label in [
            ('one_fact','plain','公共 SQL 上加入执行事实'),
            ('one_component','one_fact','执行事实上加入四链组件'),
            ('one_component','self_component','四链组件相对同格式单源组件'),
            ('one_tag','one_fact','执行事实上加入操作标签')]]))
    budget=[load('budget',ds) for ds in DS]
    sections.extend(['## 首问七槽与第五常驻链的探索性回放',
                     '第五槽在面板外数据库上选取，SParC 为 P7，CoSQL 为 P1。辅助直答槽只读问句，所有需要的请求均已真实生成。表格内依次为逻辑调用数、相对七链的逐轮与整段翻转。',
                     table(['调度','SParC','CoSQL'],[[name,*[str(h['summary'][a]['calls'])+' / '+compare(h,a,'archive') for h in budget]]
                       for a,name in [('seed4','首问七槽，后续四加一直答'),('five','五常驻'),('five_aux','五加一直答'),
                                      ('seed5','首问七槽，后续五常驻'),('seed5_aux','首问七槽，后续五加一直答')]])])
    sections+=['## 首个追问的同槽配对','每集 32 个相同前缀。思考臂的输出上限为 2,048 tokens，直答臂为 640。同一思考设置内的证据消融使用相同模板和预算。语义示例通过跨库 BGE 检索，含示例问句和示例答案，目标对话只提供问句。事实臂读取上一轮公共 SQL 的原库状态、列、行数与样例；组件与标签两臂分别再加四槽中至少三槽共有的子句及不同选项，或操作标签计数。全量共享提供四个供体上一轮的实际输出与修复 SQL。P1 轻量消融在同一轻量生成模板中读取 P1 上轮 SQL。']
    rows=[]
    for n,base,title in [('direct','think','仅问句直答'),('think','direct','仅问句思考'),('semantic','think','问句思考加异库示例'),
                     ('lite','direct','P1 上轮 SQL'),('public','direct','公共 SQL'),('facts','public','公共 SQL 加执行事实'),
                     ('components','facts','另加组件共识和分歧'),('tags','facts','另加操作标签'),('all','public','全量供体输出'),
                     ('think_public','think','思考加公共 SQL'),('think_facts','think_public','思考再加执行事实'),
                     ('think_components','think_facts','思考再加组件')]:
        vals=[]
        for v in prefix:
            s=v[n]
            vals.append(f"{s['aux_correct']} / {s['aux_correct_seven_missed']} / {wl(s['against'][base]['turn'])}")
        rows.append([title,base,*vals])
    sections.append(table(['变量','对照臂键','SParC 候选正确 / 原七槽全错而此槽正确 / 提交赢输','CoSQL 同口径'],rows))
    rows=[]
    for a in ('swap_direct','swap_think','swap_semantic','axis_a','axis_b','hedge','both_pairs8'):
        rows.append([a,*[wl(r[a]['against']['archive']['turn'])+' · '+wl(r[a]['against']['archive']['covered']) for r in prefix]])
    sections.extend(['## 七槽替换与按假设组合',
        '三个 swap 在首个追问替换第一个非核心槽，首问仍走原七链。axis_a 两槽检查沿用旧实体行和显式输出字段，axis_b 两槽检查按显示值重取成员和投影范围，每种解释都用绑定与最小编辑两种提示。hedge 各取一槽，both_pairs8 让四个子代都投票。组合实验在同一个四槽公开前缀上生成。',
        table(['组合','SParC 相对七链追问 · 覆盖赢输','CoSQL 同口径'],rows),
        '事后允许在两种同假设配对、跨假设配对和原七链提交中按金标择优，独立七链之外最多可救 '+ ' / '.join(str(v['axis_oracle']['archive'][0]) for v in audit)+' 问。这个上界包含保留原七链提交的选项，无法直接按六次调用部署。',
        '## 复现与范围',
        '用项目 CoE-SQL 环境设置 PYTHONPATH=src:.。对每个 DATASET 依次运行 generate490.py DATASET、score490.py DATASET、rollout.py DATASET，以及 generate490.py DATASET --extended 和 score490.py DATASET --extended。然后运行 budget490.py DATASET、audit490.py 和 document490.py。生成和评分基于 Qwen3-8B、本地原库与冻结修复及选择器。前三个思考共享扩展臂在查看首轮面板结果后添加。本面板未作 dev 验证。',
        '[协议](PROTOCOL.md) · [SParC 完整对话](full_sparc.json) · [CoSQL 完整对话](full_cosql.json) · [SParC 证据消融](extra_report_sparc.json) · [CoSQL 证据消融](extra_report_cosql.json) · [SParC 错误相关性及 token](audit_sparc.json) · [CoSQL 错误相关性及 token](audit_cosql.json)'])
    sections.insert(-2,'SParC 对话 236 第 2 问要求 ID 和问题描述，单源重述选了职员 ID，跨链组件臂改为问题 ID 并恢复整段。CoSQL 对话 491 第 4 问要求追加产品名，跨链组件臂又多输出了 typical_buying_price，使整段丢失。两例均为真实提交翻转，条件包作为整体受测，无法把效果归到其中某个字段。')
    (HERE/'RESULTS.md').write_text('\n\n'.join(sections)+'\n')


if __name__=='__main__':render()
