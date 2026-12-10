"""Update only the scale block in the current supplementary experiments."""
from report import DATASETS, HERE, MODELS, ROOT, read, render


def main():
    report = read(HERE / 'report.json')
    supplements = ROOT / 'docs/paper/补充实验_历史与规模对照.md'
    current = supplements.read_text()
    begin = current.index('**基座规模。**')
    end = current.index('**解析敏感性。**', begin)
    intro = (
        '**基座规模。** SParC 和 CoSQL 的全部开发集均采用 e422。'
        '三个规模使用相同七条链、旧版解析及取值策略、各链独立历史、选择器和提交前排除检查。'
        'Qwen3-8B 使用主表的冻结提交。Qwen3-4B 和 Qwen3-14B 分别从首轮按新历史重放，'
        '逐请求核对模型、提示和解码预算，完全匹配的归档回复直接复用，其余重新生成。'
        '每种配置的七条链均由同一基座生成。'
    )
    analysis = []
    for ds, title in DATASETS.items():
        row = report[ds]
        base = row['arms']['q8b']
        comparisons = []
        for size in ('q4b','q14b'):
            arm = row['arms'][size]
            diff = row['comparisons'][size]['dialogue_bootstrap']
            dialogs = arm['correct_dialogues'] - base['correct_dialogues']
            point, l, u = diff['IM-TS']
            comparisons.append(f"{MODELS[size]} 的 QM-TS 变化为 {diff['QM-TS'][0]:+.2f} 个百分点，"
                               f"IM-TS 变化为 {point:+.2f} [{l:+.2f}, {u:+.2f}] 个百分点，整段净变化 {dialogs:+d} 段")
        analysis.append(f"{title} 上，相对 8B，" + "。".join(comparisons) + "。")
    link = '[完整配对结果与复现记录](../../src/experiments/e473_e422_scale/RESULTS.md)'
    block = '\n\n'.join([intro, '\n'.join(render(report)), *analysis, link, ''])
    old_intro = ('以下比较均使用相同的选择器和提交前排除检查。重生成对照使用同批回复与统一的生成端解析器。'
                 '该解析器保留部分在主实验归档轨迹中被改写的连接和星号投影，因此规模与历史实验报告同批配对差值。')
    new_intro = ('以下比较均使用相同的选择器和提交前排除检查。完整历史共享和失败链写回基于同批重生成对照。'
                 '基座规模对照与主表共用 e422 的生成端解析流程。')
    updated = (current[:begin] + block + '\n' + current[end:]).replace(old_intro, new_intro)
    supplements.write_text(updated)
    assert all(line in supplements.read_text() for line in render(report))

    manuscript = ROOT / 'docs/paper/引言与相关工作_11-9修订.md'
    paper = manuscript.read_text()
    link_sentence = ('基座规模对照使用与主表相同的 e422 部署，'
                     '在[补充实验](补充实验_历史与规模对照.md)中报告纯 4B、8B 和 14B 的完整结果。')
    if link_sentence not in paper:
        anchor = '### 4.2 主实验结果'
        assert paper.count(anchor) == 1
        before, after = paper.split(anchor, 1)
        manuscript.write_text(before.rstrip() + link_sentence + '\n\n' + anchor + after)

    deployment = HERE.parent / 'e429_final_system/README.md'
    text = deployment.read_text()
    old = '4B 和 14B 也各自在同一重生成协议内与同批 8B 配对。'
    new = ('本目录保留 e396 同批重生成的规模记录。现行跨规模比较统一采用 e422，'
           '详细结果见[跨规模重跑](../e473_e422_scale/RESULTS.md)。')
    if old in text:
        deployment.write_text(text.replace(old, new))

    archive = ROOT / 'docs/paper/实验章节_e396.md'
    text = archive.read_text()
    note = ('> e396 归档。基座规模结果的现行版本见[补充实验](补充实验_历史与规模对照.md)。\n')
    if note not in text:
        head, body = text.split('\n', 1)
        archive.write_text(head + '\n\n' + note + body)


if __name__ == '__main__':
    main()
