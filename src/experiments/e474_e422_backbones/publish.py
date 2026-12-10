"""Write the verified cross-family rows to the manuscript supplement."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
NAMES={'oss':'gpt-oss-20b', 'r1':'DeepSeek-R1-Distill-Llama-8B', 
    'deepseek7':'DeepSeek-Coder-7B-Instruct-v1.5（4K）',
    'deepseek':'DeepSeek-Coder-6.7B-Instruct',
    'llama':'Llama-3.1-8B-Instruct',
}
DATASETS={'sparc':'SParC','cosql':'CoSQL'}
TITLE='**跨模型家族。**'
ROSE_TS = {
    'oss': {'sparc': (75.30, 59.50), 'cosql': (72.21, 46.53)},
    'r1': {'sparc': (54.30, 25.40), 'cosql': (52.07, 19.86)},
}


def read(path):
    return json.loads(path.read_text())


def main():
    reports={k:read(HERE/f'report_{k}.json') for k in NAMES if (HERE/f'report_{k}.json').exists()}
    assert reports
    intro=('各基座分别在两个完整开发集上生成七条独立历史，沿用 e422 的七个提示配置、'
           '解析、选择、提交检查和测试套件。每种基座使用自己的对话模板和贪心解码。'
           '单链参照固定为该基座的 P1，使用相同修复、候选准备和提交检查。')
    segments=[TITLE+' '+intro]
    if 'deepseek7' in reports:
        trim=[]
        for ds in DATASETS:
            x=reports['deepseek7'][ds]['generation']
            trim.append(f"{DATASETS[ds]} 的 {x.get('prompt_shortened',0)}/{x['requests']} 个请求")
        segments.append('DeepSeek-Coder-7B v1.5 使用原生 4,096 token 上下文。'
                        '超限时优先保留系统指令与当前问题并裁剪更早的上下文，'
                        f'实际缩短了 {"、".join(trim)}。表中单列其上下文预算。')
    lines=[
        '| 数据集 | 基座 | P1 QM-TS | P1 IM-TS | 七链 QM-EM | 七链 QM-EX | 七链 QM-TS | 七链 IM-EM | 七链 IM-EX | 七链 IM-TS | 七链覆盖 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    summary=[]
    for ds,title in DATASETS.items():
        for key,report in reports.items():
            r=report[ds]
            assert (r['turn_count'],r['dialogue_count'])==((1203,422) if ds=='sparc' else (1007,293))
            full=r['arms'][key]
            p1=r['arms'][key+'_p1']
            nums=[p1['qm']['ts'],p1['im']['ts'],*full['qm'].values(),*full['im'].values(),full['coverage']]
            lines.append(f'| {title} | {NAMES[key]} | '+' | '.join(f'{v:.2f}' for v in nums)+' |')
            point,l,u=r['against_p1']['paired']['IM-TS']
            w,loss=r['against_p1']['dialogues']
            summary.append(f'{title} 上，{NAMES[key]}的七链相对 P1 的 IM-TS 差值为 '
                           f'{point:+.2f} [{l:+.2f}, {u:+.2f}] 个百分点，配对改对 {w} 段、改错 {loss} 段。')
    segments.extend(['\n'.join(lines), '\n\n'.join(summary)])
    published = []
    for key, baseline in ROSE_TS.items():
        if key not in reports:
            continue
        for dataset, (rose_qm, rose_im) in baseline.items():
            full = reports[key][dataset]['arms'][key]
            qm = full['qm']['ts']
            im = full['im']['ts']
            published.append(
                f'| {NAMES[key]} | {DATASETS[dataset]} | {rose_qm:.2f} / {rose_im:.2f} | '
                f'{qm:.2f} / {im:.2f} | {qm-rose_qm:+.2f} / {im-rose_im:+.2f} |')
    if published:
        segments.append(
            '**与 Rose-SQL 的同基座比较。** 以 Rose-SQL 表 1 的发表数值为参照。'
            '表中依次报告 QM-TS 和 IM-TS，差值为百分点。'
        )
        segments.append('\n'.join([
            '| 基座 | 数据集 | Rose-SQL | e422 | 差值 |',
            '|---|---|---:|---:|---:|',
            *published,
        ]))
    block='\n\n'.join(segments)+'\n'
    result = HERE/'RESULTS.md'
    previous = result.read_text().split('\n\n', 1)[1] if result.exists() else None
    doc = ROOT/'docs/paper/补充实验_历史与规模对照.md'
    text = doc.read_text()
    begin = '<!-- e474:begin -->'
    end = '<!-- e474:end -->'
    section = begin+'\n'+block+end
    if begin in text:
        first = text.index(begin)
        last = text.index(end, first)+len(end)
        updated = text[:first]+section+text[last:]
    elif TITLE in text:
        assert previous is not None and text.count(previous)==1
        updated = text.replace(previous, section+'\n', 1)
    else:
        updated = text.rstrip()+'\n\n'+section+'\n'
    doc.write_text(updated)
    result.write_text('# e422 跨模型家族实验\n\n'+block)
    assert all(line in doc.read_text() for line in lines)


if __name__=='__main__':
    main()
