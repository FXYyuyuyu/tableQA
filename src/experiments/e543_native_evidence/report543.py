"""Summarize the two complete datasets and save the paired comparison table."""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
SETS = ('sparc', 'cosql')
ARMS = ('archive', 'seven', 'native', 'current_text', 'current_peer', 'history_own', 'history_peer')
CONTRASTS = ('current_peer-current_text', 'history_peer-history_own',
             'current_peer-native', 'history_peer-native', 'native-archive')


def read(path):
    return json.loads(path.read_text())


def pair(c, label):
    return f"{c[label+'_win']}/{c[label+'_loss']}"


def main():
    results = {ds:read(HERE / f'results_{ds}.json') for ds in SETS}
    lines = ['# e543 原生三链的证据共享', '',
             '两集皆为预先冻结的 64 段训练镜像，每轮三次逻辑调用。QM/IM 为测试套件正确轮数和全对段数。',
             '原生槽保持完整推理和独立历史。只用程序抽取证据，由 P6 接收 P1/P7 的一张卡。',
             '',
             '| 数据集 | 数据库／段／轮 | ' + ' | '.join(ARMS)+' |',
             '|---|' + '---:|'*(1+len(ARMS))]
    for ds,r in results.items():
        cells = [ds,f"{r['databases']}/{r['dialogues']}/{r['turns']}"]
        cells += ['/'.join(str(r['totals'][a][m]) for m in ('QM','IM','coverage')) for a in ARMS]
        lines.append('| '+' | '.join(cells)+' |')
    lines += ['', '表内分数列依次为 QM／IM／候选覆盖。', '',
              '| 数据集 | 对照 | QM 赢／输 | IM 赢／输 | IM Δ pp, 95% | 覆盖新增／丢失 | 新增覆盖被提交 | P6 赢／输 |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for ds, r in results.items():
        for contrast in CONTRASTS:
            v = r['pairs'][contrast]
            c = v['counts']
            interval = ', '.join(f'{x:+.2f}' for x in v['im_ci'])
            lines.append(f"| {ds} | {contrast} | {pair(c,'QM')} | {pair(c,'IM')} | [{interval}] | "
                         f"{pair(c,'cover')} | {c['new_cover_submitted']} | {pair(c,'P6')} |")
    lines += ['', '| 数据集 | 消息族 | 消息轮／段 | 首错之前或当轮触达失败段 | 组件新增／丢失 | 解析未知轮 |',
              '|---|---|---:|---:|---:|---:|']
    for ds, r in results.items():
        for typ, c in r['messages'].items():
            a = r['addressability'][typ]
            lines.append(f"| {ds} | {typ} | {c.get('fired',0)}/{a['dialogues']} | {a['could_reach_first_error']} | "
                         f"{c.get('component_win',0)}/{c.get('component_loss',0)} | {c.get('scope_unknown',0)} |")
    lines += ['', '| 数据集 | 臂 | 调用 | 输入／输出 token | 执行簇平均熵 | 同错同簇对 |',
              '|---|---|---:|---:|---:|---:|']
    for ds,r in results.items():
        for a,c in r['costs'].items():
            d = r['diversity'][a]
            lines.append(f"| {ds} | {a} | {c['calls']} | {c['prompt']}/{c['completion']} | "
                         f"{d['mean_entropy']:.3f} | {d['same_wrong_pairs']} |")
    path = HERE / 'RESULTS.md'
    path.write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
