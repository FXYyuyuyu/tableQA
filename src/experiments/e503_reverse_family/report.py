"""Write the experiment tables from scored outputs."""
import json
from pathlib import Path
H=Path(__file__).resolve().parent
load=lambda file:json.loads((H/file).read_text())
fmt=lambda a:'/'.join(map(str,a))
pair=lambda x:' · '.join(fmt(z) for z in x)
DS=['sparc','cosql']
NAMES={'llama':'Llama-3.1-8B','deepseek':'DeepSeek-Coder-6.7B','r1':'DeepSeek-R1-Distill-Llama-8B'}
out=[]
def p(s=''):out.append(s)
p('# e503 反向似然与异族单链接收')
p()
p('## 反向似然')
p()
p('在四个完整切分上使用 e498 的前两执行簇，前两簇竞争轮共 2,820 个，含追问 2,082 个。按各簇已有代表计算 Qwen3-8B 对当轮原始问句的平均 token 对数似然，澄清一并计入。前缀包含库名、历轮问句、代表 SQL 和原库列名、行数、前 3 行值。分词后将真实问题作为目标后缀，接口使用 echo 和 max_tokens=0，仅累加目标后缀的分数。消融分别去掉原库结果和历史。')
p()
p('配对 AUC 为同一轮两个代表一对一错时，正确代表得分更高的比例，同分记半。区间以数据库为单位自助抽样 3,000 次。另存对称化分差 ROC AUC 于 JSON 的 mirror_roc 字段。高分差门为本数据集训练镜像可比追问绝对分差的第 90 百分位。只在反向分数支持改变 e498 当前提交时行动。高分差正确率的分母包括改成另一条同错 SQL 的轮次。')
p()
p('| 切分 | 竞争追问 | 可判正误的追问 | 全追问 AUC | 可判纯投影对数 | 纯投影 AUC [95% 区间] | 去结果 / 去历史 | 高分差改选正确 / 改选 | 相对 e498 的 QM · IM 赢/输 |')
p('|---|---:|---:|---:|---:|---|---|---:|---|')
for s in ('train','dev'):
 for ds in DS:
    d=load(f'reverse_{ds}.json')[s];v=d['disc']['pure_follow'];a=v['full'];c=d['precision']['full_all'];lo,hi=a['db_interval']
    p(f"| {ds} {s} | {d['eligible']['follow']} | {d['disc']['follow']['full']['n']} | {d['disc']['follow']['full']['paired_auc']:.3f} | {a['n']} | {a['paired_auc']:.3f} [{lo:.3f}, {hi:.3f}] | {v['no_result']['paired_auc']:.3f} / {v['no_history']['paired_auc']:.3f} | {c['correct']}/{c['n']} | {pair(d['paired']['full'])} |")
p()
p('完整臂的 90 分位门槛分别为 '+ ' 和 '.join(f"{load('reverse_'+ds+'.json')['cuts']['full']:.3f}" for ds in DS)+' nats/token。纯投影 dev 跨门且提议改选的正确数分别为 1/3、0/1。两库均未通过 85% 改选正确率要求。')
p()
p('同一批 dev 纯投影一对一错的题上，e498 本已选对 82/95 和 39/51，完整反向排序选对 55/95 和 31/51。CoSQL 的 0.608 高于随机水平，仍低于原选择器。')
p()
p('已有 e189 在旧池测过历史与 SQL 的反向打分。此处的增量检验为原库执行结果、当前七链和多轮历史消融。原论文将正向与反向似然结合用于代码重排。本文此处只检验反向证据的独立区分力。[Zhang 等，ICML 2023](https://proceedings.mlr.press/v202/zhang23av.html)')
p()
p('按 e502 的 37 个可救轮与 160 个易伤轮定义抢救率和破坏率，净收益为正的条件是 37 × 抢救率 > 160 × 破坏率。只在一对一错的实际翻转中看精确率时，盈亏平衡点为 50%。实验仍使用建议的 85% 高分差改选正确率作保留门槛。')
p()
p('## 异族模型的候选覆盖与投票')
p()
p('各族固定使用 P1，沿用 e474 对应模型独立生成的 dev 轨迹。Llama 与 DeepSeek-Coder 使用已归档的 P1 最终 SQL 与 TS；R1 蒸馏模型有全量生成轨迹，重新修复评分并核对轮次、数据库和模型标识。R1 的骨干属于 Llama 架构。全 dev 追问为 781/714 轮，原始 Qwen 七个槽位全错为 141/159 轮，以候选 TS 计。新增覆盖使用新增候选的 TS，不能直接换算为提交增益。')
p()
p('| 数据 | P1 来源 | 单槽正确 | 七链全错中的新增覆盖 | 替换 Qwen P1 后丢失覆盖 | 7+1 相对 e498 QM · IM | 6+1 相对七槽同规则投票 QM · IM |')
p('|---|---|---:|---:|---:|---|---|')
hy={ds:load(f'hybrid_{ds}.json') for ds in DS}
for ds,d in hy.items():
 for a,n in NAMES.items():
    c=d['counts'][a]
    p(f"| {ds} | {n} | {c['single_ts']} | {c['new']} | {c['lost']} | {pair(d['extra'][a])} | {pair(d['swap'][a])} |")
p()
p('7+1 保留 e498 作为提交，在其原属领先簇且新增票使另一簇严格领先时改选。6+1 在相同 P1 位置互换骨干，两臂均用执行多数票与固定槽序。仅在追问干预，整段计入首问。')
p()
p('| 合用两条 P1 | SParC 新覆盖 | CoSQL 新覆盖 | SParC 追加双票 QM · IM | CoSQL 追加双票 QM · IM |')
p('|---|---:|---:|---|---|')
for a in ('llama_deepseek','llama_r1'):
 p(f"| {a} | {hy['sparc']['counts'][a]['new']} | {hy['cosql']['counts'][a]['new']} | {pair(hy['sparc']['extra'][a])} | {pair(hy['cosql']['extra'][a])} |")
p()
p('在 7+1 的严格领先规则下，全新执行结果只能取得一票，原 Qwen 池只要存在可执行簇，领先簇已有至少一票。因此单异族新增的覆盖无法靠这张票单独成为严格领先结果。')
p()
p('## 把另一条链的上轮信息给一个 Qwen 接收槽')
p()
p('在上轮至少一个 Llama 或 Coder 解释与 Qwen 公共提交执行结果不同的追问中，每集按哈希选 64 段不同对话、每段一轮，两个库的可选追问数分别是 '+str(hy['sparc']['eligible'])+'、'+str(hy['cosql']['eligible'])+'。面板编号已固化，避免数据库执行超时在重放时改变入选轮次。普通接收槽读 schema、问句历史与 e498 上轮提交，共享臂另读一个 P1 的上轮 SQL、原库列名、行数与样例。提示隐去模型名，固定非思考贪心解码。Qwen P1 提供同族信息量对照，R1 在相同面板追加测试。共 640 个接收槽配置实例，相同请求复用。')
p()
p('| 数据 | 信息来源 | 单槽正确 / 64 | 单槽相对普通赢/输 | 单槽相对同族赢/输 | 加一票相对普通 QM · IM | 当轮固定七槽相对普通 QM · IM |')
p('|---|---|---:|---|---|---|')
for ds,d in hy.items():
 for a in ('control','qwen',*NAMES):
    c=d['counts']['recv_'+a]; c0=d['slot'].get(a+' vs control');cq=d['slot'].get(a+' vs qwen')
    p(f"| {ds} | {NAMES.get(a,a)} | {c['correct']} | {fmt(c0) if c0 else '—'} | {fmt(cq) if cq else '—'} | {pair(d['receiver_vs_control'][a]) if a in NAMES else '—'} | {pair(d['current_seven'][a]) if a in NAMES else '—'} |")
p()
p('固定七槽回放以异族 P1 替换 Qwen P1，P4 位置使用普通或读取该异族的接收槽，其余五槽相同。供体上一轮已运行。使用冻结 e498 公共历史，未验证长期逐轮写回后的实际七调用系统。异族比较与接收槽面板都来自已多次探索的 dev，跨家族未在训练镜像或全新盲测集确认。')
p()
p('## 探索性新答案提交')
p()
p('仅当两个异族 P1 在原库与逐表抽去部分记录的扰动视图上结果均一致，且七条 Qwen 候选均未给出这一原库结果，才直接提交第一个具名供体的原 SQL。扰动可能打破外键，仅起区分作用。另报 Qwen 最大簇不超过 3 票的子集。这项回放只使用已有候选。')
p()
p('| 数据 | 供体 | 双库确认 | 七链全错且新提交正确 | 提交 QM · IM | 限低票 QM · IM |')
p('|---|---|---:|---:|---|---|')
for ds in DS:
 d=load(f'novel_{ds}.json')
 for a in ('llama_deepseek','r1_deepseek','llama_r1'):
    c=d['counts'].get(a,{})
    p(f"| {ds} | {a} | {c.get('verified',0)} | {c.get('previously_blind_and_right',0)} | {pair(d['scores'][a])} | {pair(d['scores'][a+'_weak'])} |")
p()
p('复现使用 CoE-SQL 环境，PYTHONPATH=src:.。reverse.py 按数据集、拆分打分，analyze.py 按数据集汇总。family.py、r1.py、hybrid.py、novel.py 均按数据集运行，最后执行 report.py。scored 文件保留逐轮分数和两簇输入，hybrid 与 novel 文件保留异族病例。')
(H/'RESULTS.md').write_text('\n'.join(out)+'\n')
