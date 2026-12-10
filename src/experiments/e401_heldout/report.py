"""Report patient-paired outcomes and database-level sensitivity on the fixed panel."""
import json
import sys
from collections import Counter,defaultdict

import numpy as np
from manifest import OUT,OLD,ids,read
sys.path.insert(0,str(OLD.parent/'e396_dev_history'))
from summarize import counts,difference

def paired_intervals(rows):
    records=[dict(did=r['did'],db=r['db'],arms={a:dict(final=r[a],slots=r[a+'_slots'],support=sum(r[a+'_slots'])) for a in ('schema','control')}) for r in rows]
    a,keys=counts(records,'schema');b,other=counts(records,'control');assert keys==other
    return difference(a,b,[db for _,db in keys])

def analyze(ds,old):
    rows=read(OUT/f'closed_panel_{ds}.json')
    manifest={r['did']:r['db'] for r in read(OUT/'manifest.json')['datasets'][ds]}
    by=defaultdict(list)
    for r in rows:
        assert r['db']==manifest[r['did']]
        assert all(r['schema_slots'][i]==r['control_slots'][i] for i in (0,1,3,4,5))
        by[r['did']].append(r)
    assert set(by)==set(manifest)
    head=[];dbstats=defaultdict(Counter);events=[]; control_matches=Counter();replay=Counter()
    for did,seq in by.items():
        assert [r['tid'] for r in seq]==list(range(len(seq)))
        db=manifest[did];head.append(seq[0]);s=dbstats[db];s['dialogs']+=1
        for unit,arm_pair in [('first',[(seq[0]['control']['ts'],seq[0]['schema']['ts'])]),
                              ('turn',[(r['control']['ts'],r['schema']['ts']) for r in seq]),
                              ('interaction',[(all(r['control']['ts'] for r in seq),all(r['schema']['ts'] for r in seq))])]:
            s[unit+'_wins']+=sum(y and not x for x,y in arm_pair)
            s[unit+'_losses']+=sum(x and not y for x,y in arm_pair)
            s[unit+'_net']+=sum(int(y)-int(x) for x,y in arm_pair)
        for r in seq:
            if r['control']['ts']!=r['schema']['ts']:events.append(dict(did=did,tid=r['tid'],db=db,before=r['control_winner'],after=r['schema_winner'],ts_before=r['control']['ts'],ts_after=r['schema']['ts']))
        for k in (2,6):
            c=read(OUT/ds/f'{did}-{k}-control.json')
            ref=old[did,k]
            control_matches['first_slots']+=1
            control_matches['sql_and_text_identical']+=(ref['pred_sql'],ref['response'])==(c['sql'],c['response'])
            for folder in ('closed','closed_control'):
                tr=read(OUT/folder/ds/f'{did}-{k}.json')
                assert len(tr['turns'])==len(seq)
                for t in tr['turns'][1:]:replay[folder+'_'+t['source']]+=1
    balance={}
    for u in ('first','turn','interaction'):
        nets=[v[u+'_net'] for v in dbstats.values()]
        balance[u]=dict(positive=sum(n>0 for n in nets),tied=nets.count(0),negative=sum(n<0 for n in nets),net=sum(nets),min_after_leaving_one=sum(nets)-max(nets),max_after_leaving_one=sum(nets)-min(nets))
    return dict(databases=len(dbstats),per_db=dict(sorted(dbstats.items())),balance=balance,
                paired_db_95=dict(first=paired_intervals(head),full=paired_intervals(rows)),technical_control=control_matches,
                reuse=replay,events=events,passes=(balance['first']['positive']>=2 and balance['first']['min_after_leaving_one']>0 and balance['interaction']['net']>=0))

def render_cases(cases):
    notes={'25':'按航空公司计数时，外键编号与航空公司名称作为分组输出发生分歧。',
           '32':'全列与航空公司名称分歧。同问、同池的标注冲突见逐例记录。',
           '55':'参考保留连接结果全部字段；提交只返回去重后的学生信息。',
           '56':'与 55 同问，出现相同的列范围和重复行分歧。',
           '63':'地域筛选正确，提交只返回国家名，参考要求完整记录。',
           '64':'提交同时返回国家名和洲名，参考只取洲名。',
           '66':'全表记录与去重的语言列分歧。',
           '84':'官方语言筛选条件得到保留，提交额外输出国家名。',
           '89':'共和国筛选条件得到保留，提交只返回国家名。',
           '110':'排序列与截断相同，参考要求全列。',
           '113':'亚洲筛选条件得到保留，提交只返回国家名。',
           '114':'欧洲筛选条件得到保留，提交只返回国家名。',
           '141':'提交连接人员表取姓名，正确候选直接返回符合收入条件的选手记录。',
           '154':'参考查询连接船表，提交只返回死亡记录。',
           '232':'两种格式筛选下，参考要求乐团的完整记录。',
           '373':'问句点名区号，参考却还包含州等字段。',
           '376':'两者均按班级数筛选；参考对连接结果使用全列。',
           '390':'提交按毕业日期升序且排除空值，正确候选按降序。参考方向与 least recent 的通常读法存在张力。'}
    kinds=dict(absolute_majority='绝对多数',unique_plurality='唯一相对多数',tied_largest='最大簇平票',mixed_selected='同簇',outside_clusters='提交在簇外',below_largest='非最大簇')
    lines=['# SParC 18 段仅首问错且池内有正解的审计','',
           '依据 e358 开发集归档，从修正后的七槽重建原库执行簇，逐一核对候选 TS 及最终提交。10 段有四票以上的错误多数，6 段有未过半的唯一最大错误簇，2 段为最大簇平票。18 段中没有一段的提交簇含有 TS 正解。病例分布在 8 个数据库，world_1 占 8 段。表中“正确簇”列出含正解的簇，用“总票数（其中正确数）”表示。相同原库输出的 SQL 在测试套件上可能得到不同标签。','',
           '|对话|数据库|提交簇|提交票数|正确簇|SQL 差异|','|---:|---|---|---:|---|---|']
    for r in cases:
        winner=next(g for g in r['clusters'] if g['selected'])
        good='、'.join(f"{len(g['slots'])}（{g['correct']}）" for g in r['clusters'] if g['correct'])
        lines.append(f"| {r['did']} | {r['db']} | {kinds[r['kind']]} | {len(winner['slots'])} | {good} | {notes[r['did']]} |")
    bounds=read(OUT/'identical_input_bounds.json')
    lines+=['',f"把同库、同首问、同序七条 SQL 视为相同输入，18 个目标病例落在 {len(bounds)} 个输入组，连同其余匹配对话共 {sum(len(g['dialogs']) for g in bounds)} 段。固定全部追问，每组可以保持原提交或统一改选一个槽。即使使用标签为每组选最优槽，全组相对基线也至多净增 {sum(g['maximum_net'] for g in bounds)} 段。航司一组最多保住原有两段；区号一组在两个互斥投影间改选至多打平。官方语言一组的对照在后续已错，所以其首问上的误伤不再减少全对段数。",'',
            '相同问题及完全相同七槽的对照记录见 cases18.json 的 other_identical_questions。该文件还保留了原问、七条 SQL、参考、实际提交和每个槽位的 TS 标签。']
    (OUT/'CASES.md').write_text('\n'.join(lines)+'\n')

def main():
    formal=read(OUT/'closed_report.json');ev=read(OUT/'evidence_report.json')
    result={}
    for ds in formal:
        keep=set(map(str,ids(ds,None)));old={}
        with (OLD.parent/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open() as fp:
            for d in map(json.loads,fp):
                if d['did'] in keep:
                    for k in (2,6):old[d['did'],k]=d['turns'][0]['arms']['independent']['chains'][k]
        result[ds]=analyze(ds,old)
    (OUT/'database_report.json').write_text(json.dumps(result,indent=2))
    render_cases(read(OUT/'cases18.json'))
    lines=['# e401 首轮特化的跨数据库训练确认','',
           '两集冻结 e400 原提示、基座和选择器。排除两组 e400 面板中出现的全部 93 个数据库，使用 e392 训练采样内的全部剩余对话。两臂均以自己的首轮输出延续预测历史。主比较为同期原版对特化版。第一行与第二行的分母分别来自各自清单，和 e358 开发集分开。','',
           '|训练集|库 / 段 / 轮|首轮正确数|全轮正确数|全对段数|首轮赢/输|整段赢/输|','|---|---:|---:|---:|---:|---:|---:|']
    for ds,r in result.items():
        c=formal[ds]['comparisons']['schema_control'];f=c['first']['QM-TS'];q=c['replay']['QM-TS'];d=c['replay']['IM-TS']
        lines.append(f"| {ds} | {r['databases']} / {d['n']} / {q['n']} | {f['before']} → {f['after']} | {q['before']} → {q['after']} | {d['before']} → {d['after']} | {f['wins']}/{f['losses']} | {d['wins']}/{d['losses']} |")
    dbs=[set(r['per_db']) for r in result.values()]
    lines+=['','## 跨库稳定性','',
            f'两个确认集合计 {len(set.union(*dbs))} 个不同数据库，其中 {len(set.intersection(*dbs))} 个同时出现在两集。以下分别在每个数据集内按库重采样；两集结果并非两组完全独立的数据库样本。','']
    for ds,r in result.items():
        b=r['balance']['first'];fi=r['paired_db_95']['first']['QM-TS'];im=r['paired_db_95']['full']['IM-TS'];t=r['technical_control']
        lines.append(f"- {ds} 的首轮净增、持平、净减数据库为 {b['positive']}、{b['tied']}、{b['negative']}。去掉任一库后首轮净改变范围为 {b['min_after_leaving_one']} 到 {b['max_after_leaving_one']} 轮。按库配对重采样的首轮 TS 差值为 {fi[0]:+.2f} [{fi[1]:.2f}, {fi[2]:.2f}]，IM-TS 差值为 {im[0]:+.2f} [{im[1]:.2f}, {im[2]:.2f}] 个百分点。原版 {t['sql_and_text_identical']}/{t['first_slots']} 个首轮 SQL 与携带文本逐字复现归档。")
    lines+=['','两集均无首轮 TS 翻转，按库重采样会机械地产生 [0, 0] 的首轮差值区间；该区间无法估计未观测数据库中出现翻转的可能性。SParC 的 P3/P7 首轮正确数从 60/62 升到 66/63，七链覆盖仍为 72/77。CoSQL 两槽从 86/100 升到 88/101，覆盖由 115 升至 116（新增 2 轮、丢失 1 轮）。各集只有 2 个首问的最终 SQL 文本改变，TS 正误均保持。固定原追问候选的对照见 first_report.json。']
    lines+=['','SParC 减少的两段来自不同数据库，均在第二轮由对变错。对话 236 的首问统计某位员工报告过多少问题，七条链在两臂都答对。追问要求列出这些问题的 ID 和描述，增强版 P7 返回员工 ID，正确支持由四槽减为三槽，最终选错。对话 237 的首问中 P3 由错变对；追问询问也曾上过课的学生，最终提交额外要求注册与出席对应同一门课。该轮两臂的七槽中同样只有 P7 的 TS 标签改变，池内仍有三个正确候选。']
    lines+=['','## 对已有候选的跨库裁决','',
            '只在最大簇提交与另一条现有候选来自同一单表、其余 SQL 子句完全一致且投影宽窄不同时比较。根据其他库训练首问的模式角色和参考投影形成证据；所有测试库均排除在示例库之外。辅助集独立报告折外估计。','',
            '|数据集、分层|首问数|可比|有足够异库近邻|可救轮数|实际改选|TS 轮赢/输|TS 段赢/输|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for ds in formal:
        for s in ('confirmation','auxiliary'):
            v=ev[ds][s];q=v['metrics']['QM-TS'];d=v['metrics']['IM-TS']
            lines.append(f"| {ds} {s} | {v['dialogues']} | {v['eligible']} | {v['witnessed']} | {v['possible_wins']} | {v['switches']} | {q['wins']}/{q['losses']} | {d['wins']}/{d['losses']} |")
    lines+=['','SParC 留出集 14 个有宽窄候选可比的首问中，原提交已有 12 个答对。11 个可评分对照中，区分“全列侧正确”的 AUC 为 0.80；唯一改选是把明确要求 by name 的风暴名称查询改为全列，TS 由对变错。CoSQL 11 个可比首问中原先已有 9 个答对；8 个有足够近邻的样本仅有一种正确侧标签，无法估计 AUC。这些结果显示，识别参考通常写宽还是写窄，还不足以定位应该推翻默认多数的题目。']
    promote=all(r['passes'] for r in result.values())
    lines+=['','## 决策','',('首轮特化满足预定条件，建议申请独立开发集确认。' if promote else '首轮特化未满足双集晋升条件，保留 e358 开发集主结果。')+' 本次投影证据也未在双确认集取得净收益。两个数据集各自的样本量由可用留出库决定，区间仅反映此次观察到的库间变异。','',
            '详细六指标、逐库翻转及所有开关见 closed_report.json、database_report.json、evidence_report.json。开发集 18 段的历史病例审计见 CASES.md 和 cases18.json。','',
            '在仓库根目录的 CoE-SQL 环境设置 PYTHONPATH=src:. 与 PYTHONHASHSEED=0，依次运行本目录的 manifest.py、分别带 sparc 和 cosql 参数的 run.py、evaluate.py fixed-followups、evaluate.py、audit.py、evidence.py 和 report.py，即可复现。']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
