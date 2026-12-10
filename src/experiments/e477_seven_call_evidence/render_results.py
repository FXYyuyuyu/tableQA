"""Render the paired submissions of the tested variants."""
from e477_common import DATASETS,HERE,read

ROWS=(
    ('cross_full','component-independent','A 组件移植'),
    ('cross_v2','component-independent','A-v2 组件移植'),
    ('cross','a-independent','A 组件移植 / 次簇 / M3'),
    ('waves','b-independent','B 两槽更换模板加证据'),
    ('native_b','native_b-independent','B 原模板按弱票差共享'),
    ('native_ref','native_b-independent','B 明确回指且前一轮两簇竞争'),
    ('native_ref_history','native_b-independent','B 明确回指时同时共享前轮两簇'),
    ('c','layered-independent','C 先行后列'),
    ('c_rescue','field_rescue-independent','C 明确字段加行身份检查'),
    ('m3_rescue','m3_rescue-independent','M3 加字段与行身份检查'),
    ('m3_rescue','m3_rescue-m3','字段与行身份检查相对 M3'),
    ('waves','d-independent','D 两波并直接仲裁'),
    ('waves','d-d_vote','D 直接仲裁相对同池硬投票'),
    ('probe','d-independent','D 当前问句 / 全组件核对 / 实例'),
    ('guided','d-independent','D 强共识时先查字段再看共识'),
    ('prune','prune_history-independent','剪除相邻两轮都重复的票'),
    ('prune','dedup_now-independent','只按本轮重复剪票'),
    ('scalar','scalar-independent','标量回指匹配'),
)

def pair(v):
    return '/'.join(map(str,v))

def render():
    lines=['# e477 配对提交结果','',
           '全量训练镜像 SParC 420 段、1,233 轮，CoSQL 600 段、2,058 轮。'
           '面板两集各 24 段，分别 71 与 91 轮。除行内明确注明的消融，均对各自配对的七槽独立对照。'
           '双训练套件与 e422 提交检查。','',
           '| 方案 | 分母 | SParC QM-TS 赢/输 | SParC IM-TS 赢/输 | CoSQL QM-TS 赢/输 | CoSQL IM-TS 赢/输 |',
           '|---|---|---:|---:|---:|---:|']
    for mode,comparison,label in ROWS:
        files=[HERE/f'{mode}_report_{ds}.json' for ds in DATASETS]
        if not all(p.exists() for p in files):
            continue
        both=[read(p) for p in files]
        units='面板' if both[0]['dialogs']==24 else '全训练镜像'
        v=[pair(d['comparisons'][comparison]['metrics'][m]) for d in both for m in ('QM-ts','IM-ts')]
        links=f'[{label}]({files[0].name}) · [CoSQL]({files[1].name})'
        lines.append('| '+' | '.join((links,units,*v))+' |')
    lines+=['','B 的原模板版本在 SParC 对话 256 的日期回指上，使正确执行簇从两票增加到四票并实际改对。'
             '同一个门在 CoSQL 对话 128 使只显示学生 ID 的错误簇从两票增加到三票。'
             '原本可正确显示 ID 和所参加运动的两票仍在，最终被错误簇超越。']
    lines+=['','C 与剪枝重放已有候选。A 每个被处理槽从首次前缀差异重跑到末轮；其余旧归档链轮复用。'
             'B、D 和 M3 比较各自实际七槽，在面板中保持相同逻辑调用预算。D 的直接仲裁和同一候选池硬投票做了配对。','',
             'SParC 对话 188 第三轮的 M3 槽生成了正确的完成日期字段。只加 M3 时，最终选择器仍返回测试发生日期。'
             '字段证据确认请求的是完成日期，原库和两个候选字面值生成的内存库验证了行身份多重集后，改为提交 M3 候选。'
             '这是方案开发所用案例。完整训练镜像的原独立池没有触发可带来改分的同一字段规则。','',
             '## 历史共享的完整开发集回查','',
             '| 数据集 | 全错追问 | 簇熵（bit） | 平均有效簇 | 平均槽对错误 φ | 同错且同执行 / 同错槽对 |',
             '|---|---:|---:|---:|---:|---:|']
    for ds in DATASETS:
        s=read(HERE/f'census_{ds}.json')['dev']
        a,b=s['independent'],s['shared']
        nums=[f"{a[k]:.3f} → {b[k]:.3f}" for k in ('entropy','effective_clusters','average_error_phi')]
        rate=lambda d:100*d['same_execution_wrong_pairs']/d['wrong_pairs']
        lines.append('| '+' | '.join([ds,f"{a['all_wrong']} → {b['all_wrong']}",*nums,f"{rate(a):.1f}% → {rate(b):.1f}%"])+' |')
    lines+=['','熵在原库执行簇上测量，执行异常或预算未知各自视作单独未投票。错误相关性取 21 个槽对的 TS 错误指示变量 φ 均值。'
             '五槽弱票差实际可触及的样本、全覆盖和各类分母见全量回查 JSON。']
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    render()
