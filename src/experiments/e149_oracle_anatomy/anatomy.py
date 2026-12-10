#!/usr/bin/env python3
"""e149 救援解剖(零模型调用):池里的正确答案是谁贡献的、在什么问题上贡献的、什么问题没人能答对。

锚链 = 链式改写 v2(train 上最强单链、一次调用设计)。对每一轮:
  - 锚链错时,按"与 gold 的部件差"给错误分类(evaluator 部件 F1,与 e146/e147 同一工具);
  - 救援矩阵:P(候选 c 答对 | 锚链错且错误类 = e);
  - 独有正解:只有一条候选答对的轮,那条候选是谁、在什么错误类上;
  - 全错轮:按错误类 × 级联拆;级联再细分"池里有没有哪条链的上一轮是对的"。
train 镜像与 dev 用同一套代码,看结构是否跨划分稳定。
"""
import json, os, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, 'src/experiments/e112_single_decision')
sys.path.insert(0, 'src/experiments/e143_em_diagnosis')
from mtsql.common import bootstrap_paths, dataset_dir; bootstrap_paths()
import ev as E
from normalize import normalize as ev_normalize            # 评测器兼容等价改写(补 AS / 去无用列别名 / IN→OR),须原库同结果才采用
from eval.evaluation import Evaluator, build_valid_col_units, rebuild_sql_val, rebuild_sql_col, build_foreign_key_map_from_json
from eval.process_sql import get_schema, Schema, get_sql
from eval.exec_eval import result_eq

DD = dataset_dir('sparc'); KM = build_foreign_key_map_from_json(os.path.join(DD, 'tables.json'))
EVA = Evaluator(); SCH = {}
ANCHOR = '链式改写v2'
TRAIN = {'e055首轮池': 'e147_e055fp', '两步规划': 'e147_plan2', '编辑式': 'e147_edit', 'e057首轮池': 'e147_e057fp',
         'e005': 'e147_e005', 'e007': 'e147_e007', '链式改写v2': 'e147_chainrw_v2', '编辑词表': 'e147_compedit'}
DEV = {'e055首轮池': 'e139_e055fp', '两步规划': 'e139_plan2', '编辑式': 'e139_edit', 'e057首轮池': 'e138a_full_hist',
       'e005': 'e139_e005', 'e007': 'e139_e007', '链式改写v2': 'e142_chainrw_bankv2', '编辑词表': 'e137_bi_compedit'}
NM = list(TRAIN)
SHORT = {'e055首轮池': 'e055', '两步规划': '规划', '编辑式': '编辑', 'e057首轮池': 'e057', 'e005': 'e005',
         'e007': 'e007', '链式改写v2': '链改', '编辑词表': '词表'}
CLASSES = ['只错投影', '只错条件', '只错分组/排序', '只错关键字/嵌套', '部件全对(FROM/JOIN/值)', '多部件', '无法解析']


def schema(db):
    if db not in SCH: SCH[db] = Schema(get_schema(os.path.join(DD, 'database', db, db + '.sqlite')))
    return SCH[db]


def sj(a):
    """原库执行,返回行元组列表(保留行序,供官方 result_eq 判定)。"""
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, None
    return a, [tuple(r) for r in e.rows]


def official_eq(pred_rows, gold_rows, gold_sql):
    """官方 test-suite 的结果等价(列置换不变;双空即相等;gold 有 ORDER BY 时行序须一致),在原库上执行。"""
    if pred_rows is None or gold_rows is None: return False
    try: return bool(result_eq(gold_rows, pred_rows, order_matters='order by' in gold_sql.lower()))
    except Exception: return False


def parsed(sql, db):
    sc = schema(db)
    p = get_sql(sc, sql)
    return rebuild_sql_col(build_valid_col_units(p['from']['table_units'], sc), rebuild_sql_val(p), KM[db])


def err_class(pred, gold, db):
    """锚链错误分类:按 evaluator 部件 F1 找出不满分的部件。"""
    f = part_f1(pred, gold, db)
    if f is None: return '无法解析'
    return classify(f)


def part_f1(pred, gold, db):
    try: g = parsed(gold, db); p = parsed(ev_normalize(pred, db)[0], db)
    except Exception: return None
    EVA.eval_exact_match(p, g)
    return {x: v['f1'] for x, v in EVA.partial_scores.items()}


def classify(f):
    bad = {x for x, v in f.items() if v < 1 and '(no' not in x}
    sel = {x for x in bad if x.startswith('select')}; whe = {x for x in bad if x.startswith('where')}
    grp = {x for x in bad if x.startswith('group') or x.startswith('order')}
    kw = {x for x in bad if x in ('keywords', 'IUEN')}
    kinds = [n for n, s in (('投影', sel), ('条件', whe), ('分组/排序', grp), ('关键字/嵌套', kw)) if s]
    if not kinds: return '部件全对(FROM/JOIN/值)'
    if len(kinds) > 1: return '多部件'
    return {'投影': '只错投影', '条件': '只错条件', '分组/排序': '只错分组/排序', '关键字/嵌套': '只错关键字/嵌套'}[kinds[0]]


def load(split):
    if split == 'train':
        TR = {}
        for n, r in TRAIN.items():
            d = {}
            for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'):
                t = json.loads(l); d[(str(t['dialog_id']), int(t['turn_id']))] = t
            TR[n] = d
        keys = sorted(set.intersection(*[set(v) for v in TR.values()]))
        META = {k: dict(db=TR[NM[0]][k]['db_id'], gold=TR[NM[0]][k]['gold']) for k in keys}
        SQL = {(n, k): (TR[n][k]['pred_sql'] or '').strip() for n in NM for k in keys}
        rp = 'src/experiments/e147_train_mirror/repaired.json'          # 与 dev 同口径:R1(仅外键)+R2 修复后的 SQL
        if os.path.exists(rp):
            REP = json.load(open(rp, encoding='utf-8'))
            SQL = {(n, k): REP[TRAIN[n]].get(f'{k[0]}|{k[1]}', SQL[(n, k)]) for n in NM for k in keys}
    else:
        CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
        R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
        keys = [(str(r['dialog_id']), int(r['turn_id'])) for r in R]
        META = {keys[t]: dict(db=R[t]['db_id'], gold=R[t]['gold']) for t in range(len(R))}
        SQL = {(n, keys[t]): (CH[DEV[n]]['sql'].get(str(t), '') or '') for n in NM for t in range(len(R))}
        TSL = {(n, keys[t]): bool(CH[DEV[n]]['ts'].get(str(t), False)) for n in NM for t in range(len(R))}
        return keys, META, SQL, TSL
    return keys, META, SQL, None


def analyse(split):
    keys, META, SQL, TSL = load(split)
    if TSL is not None:                                   # dev:官方 test-suite 标签
        OK = TSL
    else:                                                 # train:无 test-suite 库,原库上用官方 result_eq
        jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in NM for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
        with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, jobs, chunksize=64))
        OK = {(n, k): official_eq(EXE[(SQL[(n, k)], META[k]['db'])], EXE[(META[k]['gold'], META[k]['db'])], META[k]['gold'])
              for n in NM for k in keys}
    KS = set(keys); N = len(keys)
    prev = lambda k: (k[0], k[1] - 1) if (k[0], k[1] - 1) in KS else None
    # 锚链错误分类(同时给"最接近候选"的分类用于全错轮)
    CLS = {}
    for k in keys:
        if not OK[(ANCHOR, k)]: CLS[k] = err_class(SQL[(ANCHOR, k)], META[k]['gold'], META[k]['db'])
    return dict(keys=keys, META=META, SQL=SQL, OK=OK, CLS=CLS, N=N, prev=prev)


def report(split, D):
    keys, OK, CLS, N, prev = D['keys'], D['OK'], D['CLS'], D['N'], D['prev']
    anyok = {k: any(OK[(n, k)] for n in NM) for k in keys}
    wrong = [k for k in keys if not OK[(ANCHOR, k)]]
    print(f'\n################ {split}({N} 轮)################')
    print(f'锚链 {ANCHOR} 单链 {100*(N-len(wrong))/N:.2f};锚链错 {len(wrong)} 轮({100*len(wrong)/N:.1f}%),'
          f'其中池内有人答对 {sum(anyok[k] for k in wrong)}(= 池比锚链多出的 {100*sum(anyok[k] for k in wrong)/N:.2f}pp)')
    # (1) 救援矩阵
    print('\n(1) 救援矩阵:锚链错时,按其错误类,各候选答对的比例(%)')
    print(f'  {"锚链错误类":<22}{"轮数":>5}{"级联%":>7}' + ''.join(f'{SHORT[n]:>7}' for n in NM if n != ANCHOR)
          + f'{"池内有解":>9}{"全错":>6}')
    M = {}
    for c in CLASSES:
        ks = [k for k in wrong if CLS[k] == c]
        if not ks: continue
        cas = [k for k in ks if prev(k) and not OK[(ANCHOR, prev(k))]]
        row = [100 * sum(OK[(n, k)] for k in ks) / len(ks) for n in NM if n != ANCHOR]
        M[c] = row
        print(f'  {c:<20}{len(ks):>5}{100*len(cas)/len(ks):>7.0f}' + ''.join(f'{x:>7.1f}' for x in row)
              + f'{100*sum(anyok[k] for k in ks)/len(ks):>9.1f}{sum(not anyok[k] for k in ks):>6}')
    # 级联维度
    for nm, f in (('锚链上一轮已错(级联)', lambda k: prev(k) and not OK[(ANCHOR, prev(k))]),
                  ('锚链上一轮对(非级联追问)', lambda k: prev(k) and OK[(ANCHOR, prev(k))]),
                  ('首轮', lambda k: prev(k) is None)):
        ks = [k for k in wrong if f(k)]
        row = [100 * sum(OK[(n, k)] for k in ks) / max(len(ks), 1) for n in NM if n != ANCHOR]
        print(f'  {nm:<18}{len(ks):>5}{"":>7}' + ''.join(f'{x:>7.1f}' for x in row)
              + f'{100*sum(anyok[k] for k in ks)/max(len(ks),1):>9.1f}{sum(not anyok[k] for k in ks):>6}')
    # (2) 每条候选的独有正解与"救锚链"的主要错误类
    print('\n(2) 每条候选:救锚链的轮数 / 其中独有 / 救援集中在哪类(占该候选救援的%)')
    for n in NM:
        if n == ANCHOR:
            uq = [k for k in keys if OK[(n, k)] and sum(OK[(m, k)] for m in NM) == 1]
            print(f'  {n:<10} 锚链自身独有正解 {len(uq)}')
            continue
        res = [k for k in wrong if OK[(n, k)]]
        uq = [k for k in res if sum(OK[(m, k)] for m in NM) == 1]
        dist = Counter(CLS[k] for k in res)
        cas = sum(1 for k in res if prev(k) and not OK[(ANCHOR, prev(k))])
        print(f'  {n:<10} 救 {len(res):>3}  独有 {len(uq):>2}  级联轮占 {100*cas/max(len(res),1):>3.0f}%  | '
              + ' / '.join(f'{c} {100*v/len(res):.0f}%' for c, v in dist.most_common(3)))
    # (3) 全错轮
    aw = [k for k in keys if not anyok[k]]
    print(f'\n(3) 全错 {len(aw)} 轮({100*len(aw)/N:.1f}%),按锚链错误类:'
          + ' / '.join(f'{c} {v}' for c, v in Counter(CLS[k] for k in aw).most_common()))
    near = {}
    for k in aw:
        best = None
        for n in NM:
            f = part_f1(D['SQL'][(n, k)], D['META'][k]['gold'], D['META'][k]['db'])
            if f is not None and (best is None or sum(f.values()) > sum(best.values())): best = f
        near[k] = classify(best) if best is not None else '无法解析'
    print(f'  按**最接近 gold 的候选**的错误类:' + ' / '.join(f'{c} {v}({100*v/len(aw):.0f}%)' for c, v in Counter(near.values()).most_common()))
    fu = [k for k in aw if prev(k)]
    none_prev = [k for k in fu if not any(OK[(n, prev(k))] for n in NM)]
    some_prev = [k for k in fu if any(OK[(n, prev(k))] for n in NM)]
    print(f'  首轮全错 {len(aw)-len(fu)}({100*(len(aw)-len(fu))/N:.1f}pp)| 追问轮全错 {len(fu)}:')
    print(f'    上一轮也全错(纯级联,池里没有正确的上文) {len(none_prev)}({100*len(none_prev)/N:.1f}pp)')
    print(f'    上一轮池里有人对、这一轮全错(给了正确上文也答不对)  {len(some_prev)}({100*len(some_prev)/N:.1f}pp);'
          f'上一轮答对的链数分布 {dict(sorted(Counter(sum(OK[(n, prev(k))] for n in NM) for k in some_prev).items()))}')
    D['near'] = near; D['aw'] = aw
    return M


if __name__ == '__main__':
    MS = {}
    for split in ('train', 'dev'):
        MS[split] = report(split, analyse(split))
    common = [c for c in MS['train'] if c in MS['dev']]
    a = np.array([MS['train'][c] for c in common]).ravel(); b = np.array([MS['dev'][c] for c in common]).ravel()
    print(f'\n救援矩阵 train↔dev 逐格相关 r = {np.corrcoef(a, b)[0, 1]:.2f}(共 {len(a)} 格)')
    for c in common:
        ra, rb = np.array(MS['train'][c]), np.array(MS['dev'][c])
        others = [n for n in NM if n != ANCHOR]
        print(f'  {c:<20} train 最强救援者 {SHORT[others[int(ra.argmax())]]}({ra.max():.0f}%) / '
              f'dev {SHORT[others[int(rb.argmax())]]}({rb.max():.0f}%)')
