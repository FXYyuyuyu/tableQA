"""Validate the final-system tables in the submission manuscript against per-arm scores."""
import json
from pathlib import Path
import re

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
report=json.loads((OUT/'report.json').read_text())
paper=(ROOT/'docs/paper/引言与相关工作_11-9修订.md').read_text().splitlines()


def check(line, expected):
    numbers=re.findall(r'(?<![\d.])\d+\.\d{2}(?![\d.])',line)
    assert numbers==[f'{v:.2f}' for v in expected],(line,expected)


def for_mode(mode,coverage=False):
    vals=[]
    for ds in ('sparc','cosql'):
        r=report[ds]['arms'][mode]
        if coverage:vals.append(r['coverage'])
        vals.extend(r['six'][i] for i in (2,5))
    return vals


if __name__=='__main__':
    main=[x for x in paper if '| 本文方法（七链） |' in x]
    assert len(main)==2
    for ds,line in zip(('sparc','cosql'),main):check(line,report[ds]['arms']['full']['six'])
    groups=[('完整系统（七条','full'),('将异质链换为','sc7'),('移除选择前联合修正','no_repair'),
            ('移除提交前排除处理','no_scope'),('在显式指代追问前','selective'),('单链参照','p1')]
    selectors=[('SQL 文本投票','text'),('原库执行结果投票','execution'),
               ('固定完整系统的胜出','fixed_group'),('完整选择与代表','full')]
    chains=[('无 |','full')]+[(name+' |',f'without_p{i}') for i,name in enumerate(['分步绑定（词面检索）', '先规划再生成', '局部最小编辑', '分步绑定（语义检索）', '分步绑定（固定示范，关闭思考）', '从措辞推导操作', '自足问句改写'],1)]
    # Match chain names within the leave-one-out table.
    offset=next(i for i,line in enumerate(paper) if line.startswith('| 移除的链'))
    for kind, entries in [('components',groups),('selectors',selectors),('chains',chains)]:
        for prefix, mode in entries:
            source=paper[offset:offset+10] if kind=='chains' else paper
            matches=[line for line in source if line.startswith('| '+prefix)]
            assert len(matches)==1,(prefix,len(matches))
            check(matches[0],for_mode(mode,kind=='components'))
    cumulative = json.loads((OUT.parent/'e475_five_row_ablation/report.json').read_text())
    stages = ('p1_once', 'p1_seven', 'raw_text', 'fixed_text', 'fixed_full')
    starts = [i for i,line in enumerate(paper) if line.startswith('| 分步绑定（词面检索），单次采样 |')]
    assert len(starts) == 2
    for ds,start in zip(('sparc','cosql'),starts):
        previous = None
        for i,stage in enumerate(stages):
            values = cumulative[ds][stage]
            expected = [f'{value:.2f}' for value in values]
            if previous is not None:
                expected = [f'{cell}（{value-old:+.2f}）' for cell,value,old in zip(expected,values,previous)]
            assert [cell.strip() for cell in paper[start+i].split('|')[2:-1]] == expected, (ds,stage)
            previous = values
    print('Verified 20 archived rows and 10 cumulative ablation rows, including incremental gains.')
