import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def get(p):return json.loads((HERE/p).read_text())
def pair(p):return '/'.join(map(str,p))
def score(p):return ' · '.join(map(pair,p))
lines=['# e509 节点交换、固定链数与按需生成','','## 首问节点交换','',
       '训练镜像每集按固定哈希抽 32 段有追问的对话，再用独立哈希从 21 对槽中选一对。首问结束后交换一次，只重生成两槽对第二问的回答，使用原生模板、检索和解码。各臂其余五槽相同。独立臂也同批生成。SQL 臂互换 SQL，更新解析状态和历史文本中的 SQL。节点臂同时互换 SQL、状态与整条归档响应。两个受体都从同一旧快照读取。所有分支使用相同预算与正式 TS 评分，多数票按原槽序选代表。IM 仅将当轮变化计入冻结的完整对话。','',
       '| 训练面板 | 模式 | 改变请求/64 | 双槽 TS 赢/输 | 七槽覆盖赢/输 | 最终 QM · IM 赢/输 | 平均执行簇熵 | 同错同簇对数 |','|---|---|---:|---:|---:|---|---:|---:|']
for ds in ('sparc','cosql'):
    res=get(f'result_{ds}.json')['result']
    for a,r in res.items():
        lines.append(f"| {ds} | {a} | {r['changed_prompts']} | {pair(r['slot'])} | {pair(r['coverage'])} | {score(r['outcome']) if r['outcome'] else '基准'} | {r['entropy']:.3f} | {r['wrong_pairs']} |")
lines+=['','## 按上轮修复后 SQL 的执行结果分层','','每格为在对应层实施交换、其他轮沿用对照时的 QM · IM 赢/输。异结果层也包括无法执行的情形。','','| 数据 | 交换内容 | 同执行结果（段数） | 同结果 QM · IM | 其余（段数） | 其余 QM · IM |','|---|---|---:|---|---:|---|']
for ds in ('sparc','cosql'):
    for a in ('node','sql'):
        r=get(f'result_{ds}.json')['result'][a]
        x,y=r['same'],r['different']
        lines.append(f"| {ds} | {a} | {x['dialogues']} | {score(x['score']['active'])} | {y['dialogues']} | {score(y['score']['active'])} |")
lines+=['','## 固定槽数','','排除两个 dev 的数据库后，仅在训练镜像选择各规模的单一跨集配置。依次最大化两集平均 QM、IM 和覆盖，保留原槽序。以下为完整 dev 上相对原七槽普通执行投票的配对计数。','','| K | 槽位 | SParC QM · IM · 覆盖 | CoSQL QM · IM · 覆盖 |','|---|---|---|---|']
for size,r in get('sizes.json').items():
    lines.append(f"| {size} | {r['slots']} | {score(r['dev']['sparc'])} | {score(r['dev']['cosql'])} |")
lines+=['','## 逐轮提前提交','','按 P1 至 P7 的固定优先级，已有领先簇即使让余票全部支持任一对手也能获胜（计入同票优先级）时停止。之后再次需要某链时，依序补齐其私有历史。在冻结轨迹上逐轮断言所选槽号与七槽完全相同。统计为每次生成一个槽位的调用数，实际在线延迟、解码波动与 e498 选择器需要单独验证。','','| 数据 | 轮数 | 提前结束轮 | 补算调用 | 总调用 / 原预算 | 节省 | 单轮最高调用 |','|---|---:|---:|---:|---:|---:|---:|']
for ds,m in get('lazy.json').items():
    for s,r in m.items():
        lines.append(f"| {ds} {s} | {r['turns']} | {r['early']} | {r['catchup']} | {r['actual']} / {r['baseline']} | {1-r['actual']/r['baseline']:.2%} | {r['max_calls_at_turn']} |")
(HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
