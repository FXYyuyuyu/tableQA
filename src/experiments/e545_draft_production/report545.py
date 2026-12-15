"""Render complete paired production and consumer summaries."""
from run545 import HERE,read

DATA=('sparc','cosql')
POOLS=('native','hetero','homo')
SLOTS=('r','o','j','j1','j6')


def frac(a,b):
    return f'{a}/{b}'


def make():
    results={d:read(HERE/f'results_{d}.json') for d in DATA}
    rows=['# e545 候选链草案生产审计','',
          '每个生产臂每轮三次请求。两集自然面板各 32 段，基线为同一面板上已实际生成的原生归档。',
          '同质目标保留原生骨架差异，统一采用联合求解指令。草案结构指标为参考 SQL 严格匹配。',
          '',
          '| 数据集 | 段／轮 | 臂 | QM／IM／覆盖 | 各槽正确轮 | 各槽独有正确 | 执行簇熵 |',
          '|---|---:|---|---:|---:|---:|---:|']
    for d,r in results.items():
        for a in POOLS:
            v=r['arms'][a]
            format_slot=lambda k:'/'.join(str(v.get(f'{k}_{i}',0)) for i in range(3))
            rows.append(f"| {d} | {r['dialogues']}/{r['turns']} | {a} | {v['QM']}/{v['IM']}/{v['coverage']} | "
                        f"{format_slot('slot')} | {format_slot('unique')} | {v['mean_entropy']:.3f} |")
    rows+=['','| 数据集 | 配对 | QM 赢／输 | IM 赢／输 | IM 95% 区间 pp | 覆盖增／失 |',
           '|---|---|---:|---:|---:|---:|']
    for d,r in results.items():
        for name,data in r['contrasts'].items():
            c=data['counts']
            pair=lambda k:frac(c[k+'_win'],c[k+'_loss'])
            interval=', '.join(f'{v:+.2f}' for v in data['im_ci'])
            rows.append(f"| {d} | {name} | {pair('QM')} | {pair('IM')} | [{interval}] | {pair('cover')} |")
    rows+=['','| 数据集 | 槽 | 结构草案 | SQL 前草案或重述 | REL 匹配／可解析 | OPS 匹配／可解析 | 关系键已核验 | 联合结构匹配 | 变更匹配／可判 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for d,r in results.items():
        for s in SLOTS:
            x=r['skills'][s]
            a=frac(x['draft_rel'],x['draft_rel_available'])
            b=frac(x['draft_ops'],x['draft_ops_available'])
            c=frac(x['change_matches'],x['change_testable'])
            rows.append(f"| {d} | {s} | {x['parsed']} | {x['before_sql']} | {a} | {b} | {x['draft_key_bound']} | {x['draft_joined']} | {c} |")
    rows+=['','| 数据集 | 三链 | 关系匹配（槽序） | 运算匹配（槽序） | 单链独有正确 REL | 单链独有正确 OPS |',
           '|---|---|---:|---:|---:|---:|']
    paths={'native':('p1','p6','p7'),'hetero':('r','o','j'),'homo':('j1','j6','j')}
    for d,r in results.items():
        for a,names in paths.items():
            s=[r['skills'][f'{a}/{name}'] for name in names]
            args=[' / '.join(str(t.get(k,0)) for t in s)
                  for k in ('sql_rel','sql_ops','unique_correct_draft_rel','unique_correct_draft_ops')]
            rows.append(f"| {d} | {a} | "+' | '.join(args)+' |')
    rows+=['','| 数据集 | 源组合 | 键接口可执行／TS 正确／新增覆盖 | 对象通过但键未核验，可执行／TS 正确／新增覆盖 |',
           '|---|---|---:|---:|']
    for d,r in results.items():
        for s,x in r['complements'].items():
            if (not x.get('compatible') and not x.get('object_only') and s!='hetero/r+o'):
                continue
            fields=[' / '.join(str(x.get(k,0)) for k in ks)
                    for ks in [('compatible','correct','new_cover'),('object_only','object_only_correct','object_only_new_cover')]]
            rows.append(f"| {d} | {s} | "+' | '.join(fields)+' |')
    rows+=['','| 数据集 | 臂 | 调用 | 输入／输出 token | 单槽记录时延中位秒 |',
           '|---|---|---:|---:|---:|']
    for d,r in results.items():
        for a,m in r['costs'].items():
            rows.append(f"| {d} | {a} | {m['calls']} | {m['prompt']}/{m['output'] if m['output'] is not None else '缺归档'} | "
                        f"{m['recorded_slot_seconds_median']:.2f} |")
    for d,r in results.items():
        rows+=['',f"{d} 的结构参考可解析 {r['reference_parsed']}/{r['turns']} 轮。",
               f"{d} 的 R+O 构造分解为 {r['complements'].get('hetero/r+o',{})}。",
               f"{d} 的整段覆盖机会为 {r['reach']}。"]
        for a in POOLS:
            data=[c for name,c in r['pairs'].items() if name.startswith(a+'/')]
            phi=[c['phi'] for c in data if c['phi'] is not None]
            mean=sum(phi)/len(phi) if phi else None
            rows.append(f"{d} {a} 的三对链错误相关系数均值 "
                        f"{mean if mean is None else f'{mean:.3f}'}，同错同簇对数 {sum(c['same_wrong'] for c in data)}。")
    rows+=['','## 固定前缀消费检查','',
           '| 数据集 | 样本 | 位点 | 私有 | REL | OPS | 并列 | 接口化 | 公共 | Oracle | 联合独有／新覆盖 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for d in DATA:
        file=HERE/f'consumer_results_{d}.json'
        if not file.exists():
            rows.append(f'| {d} | 无触发实验 | 0 | — | — | — | — | — | — | — | — |')
            continue
        r=read(file)
        for group,c in r['totals'].items():
            numbers=' | '.join(str(c[f'{a}_correct']) for a in ('private','rel','ops','concat','linked','public','oracle'))
            rows.append(f"| {d} | {group} | {c['n']} | {numbers} | {c['linked_unique']}/{c['new_linked']} |")
    (HERE/'RESULTS.md').write_text('\n'.join(rows)+'\n')


if __name__=='__main__':
    make()
