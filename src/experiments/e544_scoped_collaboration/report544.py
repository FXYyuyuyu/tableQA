"""Summarize distinct attribution and deployment comparisons."""
import json
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent
SET=('sparc','cosql')
ARMS=('native','text','fact','protected_text','protected_fact','guard_only','p7','p1','concat','aligned','public')
PAIRS=('protected_fact-fact','protected_fact-protected_text','protected_fact-guard_only',
       'protected_fact-native','aligned-concat','aligned-public','aligned-p1','aligned-p7','aligned-native')

def read(p):
    return json.loads(p.read_text())

def report():
    lines=['# e544 双供体局部语义变更', '',
           '原生三次调用，模型只生成完整 SQL。保护、双源和选择核验均单列。',
           '自然面板从未用于 e543 的储备 按固定哈希抽取。此前讨论过的示例已排除并按同一排序替换。触发诊断单列。','',
           '| 面板 | 数据集 | 段／轮 | '+' | '.join(ARMS)+' |',
           '|---|---|'+'---:|'*(1+len(ARMS))]
    results={}
    for panel in ('holdout','targeted'):
        for ds in SET:
            r=read(HERE/f'results_{panel}_{ds}.json')
            results[panel,ds]=r
            counts=['/'.join(str(r['totals'][a][k]) for k in ('QM','IM','coverage')) for a in ARMS]
            lines.append(f"| {panel} | {ds} | {r['dialogues']}/{r['turns']} | "+' | '.join(counts)+' |')
    lines+=['','分数单元依次是 QM 正确轮／IM 正确段／候选覆盖轮。','',
             '| 面板 | 数据集 | 对照 | P6 赢／输 | QM 赢／输 | IM 赢／输 | IM 差的 95% 区间 pp | 覆盖赢／输 |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for (panel,ds),r in results.items():
        for k in PAIRS:
            v=r['comparisons'][k]
            counts=[f"{v['counts'][key+'_win']}/{v['counts'][key+'_loss']}" for key in ('P6','QM','IM','cover')]
            ci=', '.join(f'{x:+.2f}' for x in v['im_ci'])
            lines.append(f'| {panel} | {ds} | {k} | '+' | '.join([*counts[:3],f'[{ci}]',counts[3]])+' |')
    lines+=['','| 面板 | 数据集 | 保护可发轮／先于或等于首错段 | 双源轮／先于或等于首错段 | 两源绑定不同 | 选择核验改选 |',
             '|---|---|---:|---:|---:|---:|']
    for (panel,ds),r in results.items():
        print(panel,ds,r['opportunity'],r['selection_switches'])
        sc=r['workflow'].get('protected_fact-fact',{}).get('on_message',0)
        ds_count=r['opportunity'].get('dual',0)
        c=r['costs']
        lines.append(f"| {panel} | {ds} | {sc}/{c['protected_fact'].get('first_error_reached',0)} | "
                     f"{ds_count}/{c['aligned'].get('first_error_reached',0)} | "
                     f"{r['opportunity'].get('distinct_sources',0)} | {len(r['selection_switches'])} |")
    lines+=['','| 评估集合 | 数据集 | 同前缀位点 | 原生 P6 | 公共等长 | P7 | P1 | 拼接 | 对齐 | 对齐独有新增池覆盖 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for ds in SET:
        f=read(HERE/f'fixed_scores_{ds}.json')
        for panel,c in f['counts'].items():
            results_count=' | '.join(str(c.get(a+'_correct',0)) for a in
                                    ('native','public_matched','p7','p1','concat','aligned'))
            lines.append(f"| {panel} | {ds} | {c['sites']} | {results_count} | {c['new_cover_joint_only']} |")
    lines+=['','固定历史的各配对位点完全共用前缀。公共等长版的提示长度由服务端 token 用量核对。','',
             '| 面板 | 数据集 | 臂 | 逻辑调用 | 实跑 P6 | 已归档输入 | 新输入／输出 | P6 壁钟中位数秒 |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for (panel,ds),r in results.items():
        for a in ('native','protected_fact','aligned'):
            c=r['costs'][a]
            clocks=[s['wall_seconds'] for f in (HERE/'rollouts'/panel/ds).glob(f'*-{a}.json') for s in read(f) if s['request']]
            lines.append(f"| {panel} | {ds} | {a} | {c['calls']} | {c['live_p6']} | {c['archived_prompt']} | "
                         f"{c['prompt_p6']}/{c['completion_p6']} | {median(clocks) if clocks else 0:.2f} |")
    for ds in SET:
        p=read(HERE/f'profile_{ds}.json')
        a=read(HERE/f'complement_audit_{ds}.json')
        lines+=['',f"{ds} 原自然及触发面板共 {p['rounds']} 轮，程序提取用时 {p['producer_seconds']:.2f} 秒，"
                     f"执行缓存未命中 {p['execution_cache']['misses']} 次，值探查未命中 {p['value_cache']['misses']} 次。"
                     f"全训练镜像强互补审计 {a['counts']['followups']} 轮，双异质组件通过 {a['counts'].get('joint_routes',0)} 轮。"]
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    report()
