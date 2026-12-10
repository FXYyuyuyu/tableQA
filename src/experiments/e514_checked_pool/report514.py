"""Summarize frozen candidate pools and all matched interventions."""
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
OLD=next(HERE.parent.glob('e513_*'))
def load(p):return json.loads(p.read_text())
def pair(a,b): return f"{sum(y and not x for x,y in zip(a,b))}/{sum(x and not y for x,y in zip(a,b))}"
def fr(r,k):return sum(x[k] for x in r)
def table(headers,rows):
    return '\n'.join('| '+' | '.join(map(str,x))+' |' for x in [headers,['---']*len(headers),*rows])
def main():
    sections=['# e514 可执行核验与保留私有候选的跨链纠偏',
    '目标是检验跨链信息能否在单槽、候选覆盖、最终提交三个层次同时起作用。按任务族配对，新增领域沿用相同两表结构和四种任务模板。一个合成答案须在四个 SQLite 实例上全部正确。实例 0 也用于推理期执行，其余三个仅用于评分。以下分别给出最终提交、完整对话和保留池内至少一条正确 SQL 的任务数。']
    panels=[('既有题','original',OLD),('第一批新领域','explore',HERE/'fresh'),('规则冻结后的新领域','confirm',HERE/'confirm'),('第三批新领域','prospective',HERE/'prospective')]
    rows=[];distance=[];slot=[];details=[]
    for name,key,folder in panels:
        r=load(HERE/f'strict_{key}.json');pred=load(folder/'predictions.json')
        for c in sorted({x['cond'] for x in r}):
            s=[x for x in r if x['cond']==c];by=[x['base'] for x in s];chk=[x['checked'] for x in s];cross=[x['cross']['y'] for x in s]
            assert all(not x['cross']['calls'] and (not x['base_cov'] or x['cross']['cov']) for x in s)
            if key=='original':distance.append([c,len(s),sum(by),sum(chk),sum(cross),pair(chk,cross)])
            if c!='far':continue
            pre=[all(z['y'] for z in pred if z['family']==x['family'] and z['condition']==c and z['arm']=='base' and not z['final']) for x in s]
            im=lambda v:sum(ok and y for ok,y in zip(pre,v))
            rows.append([name,len(s),f'{sum(by)} / {sum(chk)} / {sum(cross)}',f'{im(by)} / {im(chk)} / {im(cross)}',f"{fr(s,'base_cov')} → {sum(x['cross']['cov'] for x in s)}",pair(chk,cross)])
            for x in s:
                if x['cross']['accepted']:
                    z=x['cross_child'];details.append([name,x['family'],z['anchor_slot']+1,z['body_slot']+1,int(x['base_cov']),int(z['correct'])])
        variants=load(folder/'checked.json' if key!='original' else HERE/'long.json')
        for m in ('replace','unique','append'):
            s=[x for x in variants if x['mode']==m and x['condition']=='far']
            slot.append([name,m,len(s),f"{fr(s,'wins')}/{fr(s,'losses')}",fr(s,'lost_unique'),fr(s,'covered'),fr(s,'y')])
    sections+=['## 第七轮远距回指，零额外模型调用',
    '每条链生成的末轮操作引用命名关系，由各自的历史 SQL 填入。用含有错年、错地区、重复活动、无活动、单次未越阈但累计越阈的微型库核验历史名单，用空名单和单成员检查末轮操作。探针的期望来自已知任务语法。先选原池中两部分均通过的解。若无，同时存在合格的名单和合格的操作，则组合这两条链，作为单独候选；否则回退。所有私有 SQL 保留。七槽仍各生成一次，新增候选只用确定性绑定、执行。远距合成实验的七槽使用受控简化提示，与自然基准原生七链不同。',
    table(['面板','段','末轮提交 独立 / 只核验 / 核验＋交叉','整段 独立 / 只核验 / 核验＋交叉','覆盖 独立→交叉','交叉对只核验 赢/输'],rows),
    '实际采用的零调用交叉如下，槽号从 1 开始。',
    table(['面板','任务','名单槽','操作槽','原池已覆盖','子代四库正确'],details),
    '相同 20 个任务族的轮数和距离对照。short 为三轮近距、near 为七轮近距、far 为七轮远距。',
    table(['条件','任务族','私有','只核验','加交叉','交叉赢/输'],distance),
    '## 纠偏是否必须牺牲原池',
    '第一版四实体探针的逐槽对照。replace 可覆盖原 SQL；unique 只允许替换仍有一份完全相同 SQL 的槽；append 追加合格子代并保留原候选。一个起源槽最多一票。丢失是每轮消失的不同原 SQL 数之和。保护不同 SQL 可以保证原池覆盖；进入最终核验投票的候选仍是子集。',
    table(['面板','处理','题','槽改对/改错','消失原 SQL','覆盖','末轮提交正确'],slot),
    '增强的探针也对比了必要时再调用模型一次来自修操作。旧 20 题的私有与交叉均为 16，额外修复均调用 1 次；前两批新领域分别为 12/12 和 11/12，私有与交叉相同。私有方案在这两批共调用 5 次，交叉调用 3 次。所有对照都复用同一操作生成预算。']
    sections+=['## 第八轮是否继承纠偏',
    '每个新增领域任务派生两个第八轮分支，同一段前七轮只计一个任务族。比较两种第七轮提交来源：仅核验与核验后允许组合。两臂在第八轮共享同一组七条冻结操作，公开结果路径是一个附加候选。若末轮失去对上轮信息的读取，正确来源本身不足以改善提交。仅在七个操作均未达标时启动一次修复，可选择完整模式或只暴露上轮输出表的模式。两种输入分别测评，每个实际策略最多八次调用，不能将两次修复顺次算作等预算。原七槽仍各有自己的历史。']
    rr=[]
    for label,root,nxfile in [('已看过的两批',HERE,'next_repair.json'),('第三批',HERE/'prospective','repair.json')]:
        nxt=load(root/'continuation.json');reg=load(root/nxfile);scope=load(root/'scope.json')
        for kind in ('dependent','new_topic'):
            s=[x for x in nxt if x['kind']==kind];a=[x['checked'] for x in s];b=[x['cross'] for x in s]
            rr.append([label,kind,'原七个操作',len(s),fr(s,'private'),sum(a),sum(b),pair(a,b),0])
        for rule,r in [('全模式反馈',reg),('限上轮输出表反馈',scope)]:
            a=[x['checked'] for x in r];b=[x['cross'] for x in r]
            rr.append([label,'dependent',rule,len(r),'同上',sum(a),sum(b),pair(a,b),f"{fr(r,'calls')}（通过 {fr(r,'repair_pass')}）"])
    sections.append(table(['面板','分支','当轮操作','段','七私有','上轮只核验','上轮加交叉','交叉赢/输','额外修复调用'],rr))
    ops=load(HERE/'operations.json')
    oa=[x['checked'] for x in ops];ob=[x['cross'] for x in ops]
    sections.append(f'事后诊断：对七槽操作全部不合格的题，枚举只读结果表上的取值、计数、聚合、加减等操作，只在恰有一种操作通过测试时补入。36 个依赖续问中有 {sum(x["matched"] is not None for x in ops)} 个得到唯一匹配。相同的当轮操作下，私有七槽中只核验的上轮来源为 {sum(oa)}/36，允许第七轮交叉的来源为 {sum(ob)}/36，逐题 {pair(oa,ob)}。唯一差异是 archives-2，两臂执行同一条 SELECT n + 1 FROM last_result。绝大部分提升来自当轮操作补全。操作库在三批结果都已查看后添加，期望输出来自任务模板。')
    nat=load(HERE/'reserve.json')
    nr=[]
    for ds,v in nat.items():
        c=v['metrics'];qm,im=v['changes']['reserve']
        nr.append([ds,v['dialogues'],v['turns'],c['admissions'],c['entropy_up'],f"{c['coverage_gain']}/0",f"{c['slot_gain']}/{c['slot_loss']}",'/'.join(map(str,qm)),'/'.join(map(str,im))])
    sections+=['## SParC 和 CoSQL 原生候选',
    '对 e511/e512 的同批配对轨迹做回放。若一个由共享产生的候选可执行且未出现在原七条 SQL 中，只允许用它替换仍有完全相同备份的原 SQL，并要求原库执行签名的 Shannon 熵不下降（失败签名合为一类）。多个可用位置取换入后熵最高、同分槽序最靠后者。随后按原七票选。逐轮断言全部原 SQL 仍在投票、实测熵不下降、原有覆盖不丢失。该检验同时需要原候选与共享候选，在线实现可能需要第八次调用和共享轨迹维护。此处使用原生七槽简单执行投票，绝对数不直接与 e498 主表相比。',
    table(['数据','对话','轮','换入','执行熵上升轮','覆盖赢/输','被换槽改对/改错','QM 赢/输','IM 赢/输'],nr),
    '另一种迁移测试把简单计数追问放到空数据库，检验是否应返回单行零。以归档选择器为基线，SParC train/dev 的逐轮赢输分别为 0/0、1/1，CoSQL 为 2/2、0/2。金标也未通过探针或未能执行的触发数分别为 6/74、6/73、35/145、14/67。由宽泛语言线索推断期望输出具有实质误判风险。',
    '## 证据边界',
    '构造集考察显式命名名单，探针、结果列接口以及第八轮操作类别都利用了人工可识别的模板。第八轮新话题有显式标记，通过门控回到原七链。相同任务的分支、不同长度与 SQL 数据世界不能当成独立样本。我们没有做随机分配的独立人工语义标注，也没有证据把原基准效果归因于标注或轮数。原池不丢失正确答案是候选保留性质；选择器仍可能提交错误，原库执行熵也不等同于语义多样性。',
    '复现顺序：checked514.py、fresh514.py、confirm514.py、strict514.py、continuation514.py、nextcheck514.py、nextrepair514.py、scope514.py、prospective514.py、scope514.py prospective、operators514.py 和 report514.py；自然基准使用 natural514.py sparc/cosql 和 reserve514.py。使用项目 CoE-SQL 环境及 PYTHONPATH=src:.，在线生成沿用本地 Qwen3-8B 服务。原始合成数据、题目分支、预测、探针结果和修复输出均保存在本目录。']
    (HERE/'RESULTS.md').write_text('\n\n'.join(sections)+'\n')
if __name__=='__main__':main()
