"""Summarize frozen scores without transcribing paired flips by hand."""
import json
from pathlib import Path
H=Path(__file__).resolve().parent
def read(f):return json.loads((H/f).read_text())
def pair(s):return ' · '.join('/'.join(map(str,s[k])) for k in ('qm','im'))
def main():
    summary=read('summary.json')
    text=['# e494 跨轮前两簇信念与独立接收槽','',
    '所有门控只依赖已见问句与候选；七条私有轨迹冻结。每格先报 QM-TS 赢/输，再报 IM-TS 赢/输。整段按完整对话计算，未触发轮保留在分母内。上一轮簇的正确性归因使用固定槽序代表的 TS，原库同簇内其他候选可能有不同 TS。','',
    '## 选择端','',
    '严格版只在追问有操作线索、当前前二簇票差至多一票时比较，只有两侧实体可核验或均可核验计数才允许先验改变决定。训练上 SParC、CoSQL 分别有 46、71 轮通过门控，只有 1、0 轮出现区分信号，全部提交不变。上一轮第一簇代表错而第二簇代表对的追问有 42、66 个，其中本轮覆盖但错选 13、20 个。','',
    '扩大版对每个有回指或排除线索的追问的七个候选计算一致性。实体主键集合比较优先，同源普通列的实际非空取值集合作为补充；计数可对照上轮结果行数。根据问句检查相等、子集、不相交或计数；未知得零，成立与冲突分别得 +1、−1。按上轮前两簇票数归一加权，再按当前簇内成员取平均。竞争者的先验优势须严格超过它相对冻结提交簇的票数劣势。仍有多个代表时按证据与固定槽序决定。原库上结果关系不能证明问句要求该关系。','',
    '| 集合 | 单簇相对七链 | 双簇相对七链 | 双簇相对单簇 | 按问句提到的独有值切换相对双簇 | 上轮金标代表诊断相对双簇 |',
    '|---|---|---|---|---|---|']
    for split in ('train','dev'):
        for ds in ('sparc','cosql'):
            s=read(f'all_{split}_{ds}.json')['scores'];text.append('| '+' | '.join([ds+' '+split]+[pair(s[k]) for k in ('one','both','both_vs_one','mention_vs_both','oracle_vs_both')])+' |')
    text+=['','金标诊断仅在离线分析中使用：有 TS 正确的上轮代表时只向正确代表分配质量，其余维持原权重。该项只检查当前关系打分器的敏感度。','',
    '## 新生成的辅助槽','',
    '前轮至少有两种可执行解释、当轮前二票差至多一票时触发。在同一批轮次用本地 Qwen3-8B 分别生成三个匹配的非思考临时槽，输入为 DDL 和截至当轮的问句，观察列表依次为空、仅第一簇、前两簇。观察包含票数、执行状态、列名、总行数及至多三行原库样例。每臂在触发轮单独增加一次调用。初次哈希面板每集 48 轮，扩展到全部训练触发轮后，维持原配置在完整 dev 验证。复用了冻结修复与选择栈。dev 再逐轮核对正式提交 guard 与 e422 的七链 SQL。','',
    '| 集合 | 触发数 | 无/单/双槽答对数 | 双簇相对七链 | 双簇相对无证据 | 双簇相对第一簇 | 双簇新增覆盖 |',
    '|---|---:|---|---|---|---|---:|']
    for k,r in summary.items():
        s=r['scores'];text.append('| '+' | '.join(map(str,[k,r['n'],' / '.join(str(r['slot'][a]) for a in ('blind','first','both')),pair(s['both']),pair(s['both_vs_blind']),pair(s['both_vs_first']),r['new_coverage']['both']]))+' |')
    text+=['','## 原生 P7 的私有上下文','',
    '限定上一轮 P7 与其余六槽第一簇不同且六槽有第二簇，从前述训练触发池按相同哈希顺序最多取 24 轮/集。三臂共用 P7 原生改写、检索、解码配置以及相同私有历史，供体票数与代表均从其余六槽计算。分别重跑普通 P7、附第一簇观察、附双簇观察。追加实验在七链之外加一槽，替槽实验在同一私有历史前缀上将该输出替代 P7。替槽是单步干预，未滚动重生成后续 P7 私有状态。','',
    '| 集合 | 触发池 / 面板 | 无/单/双槽答对数 | 双簇相对单簇（追加） | 双簇相对单簇（替槽） | 双簇相对七链（替槽） |',
    '|---|---|---|---|---|---|']
    for ds in ('sparc','cosql'):
        p=read(f'panel_{ds}_native.json');d=read(f'online_{ds}_native.json');s=d['scores'];e=d['events']
        text.append('| '+' | '.join([ds,f"{p['eligible']} / {len(e)}",' / '.join(str(sum(x['aux'][a] for x in e)) for a in ('blind','first','both')),pair(s['both_vs_first']),pair(s['swap_both_vs_swap_first']),pair(s['swap_both'])])+' |')
    text+=['','## 配对病例与适用范围','',
    '上轮实际提交错误但第二簇代表正确，训练镜像分别有 41、62 个追问；其中本轮原池覆盖而错选的有 13、19 个。可部署规则不访问这些标签。CoSQL 训练的金标锚点诊断救回的两轮都在 movie_1 对话 474，整段仍错。','',
    '训练 SParC 对话 72 的 Florida 追问中，双簇临时槽给出正确州筛选，带动最终提交与整段改对；七链原池已有解。SParC dev 对话 56 中，双簇相对单簇的逐轮胜出发生在原七链已对、三个辅助槽自身都错的追问。dev 的“上一轮实际提交错、第二簇对”在线门内分别有 10、4 个追问。双簇相对单簇在这批轮次的辅助槽正确数从 0 变为 1、从 0 变为 0，提交正确数分别维持 1、2。','',
    'belief.py 与 all_slots.py 复算冻结选择；opportunity.py 核对上轮正式提交。online.py、score.py、dev_online.py 和 report.py 负责三臂生成与正式提交，native_slot.py 复用原生 P7 提示。attribution.py 核验 dev 子组及翻转病例。所有对比使用同一数据集内的逐轮配对；dev 此前已用于多轮研究，少量翻转只作探索性报告。']
    (H/'RESULTS.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':main()
