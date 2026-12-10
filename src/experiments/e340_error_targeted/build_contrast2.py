#!/usr/bin/env python3
"""e340 第 2 点:对比库 v2。来源 = e339 contrast_raw.jsonl(1554 条,已过确定性过滤)。
再过:e339 二次过滤(投影子集 / 只差 OUTPUT)、D1 外键自等、D2 gold 无独立复现、D3 错 SQL 是后处理产物。
原因重写:只给待审 SQL 与问题，不给 gold；模型可以回答 NO_BASIS。
否则必须原样引用问句里的词(QUOTE,程序逐字核对),原因不许用推测词。"""
import json, os, re, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO); sys.path[:0] = [REPO, 'src', 'src/experiments/e339_diverse_prompts', 'src/experiments/e335_flow_paradigms', 'src/experiments/e340_error_targeted']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.planning.transition import _dk
from build_contrast import run, prev, RULE, HEADER
from delta_parts import parts
E = 'src/experiments/e340_error_targeted'; D3 = 'src/experiments/e339_diverse_prompts'; C3 = 'src/experiments/e330_clean_resources'
PROMPT_VERSION = 'goldblind-2.2-correct-results'
SYS = ('You review one SQL query written for one question. You are shown the question, its preceding conversation, the query, and what it returned. You are not shown an answer key.\n'
       'Decide whether the WORDS of the question themselves show that the query does not answer it.\n'
       'The query executed successfully. Do not claim syntax errors, missing columns or tables, or invalid data types. Empty results or unusual values alone do not prove an error.\n'
       'Requests asking "who" or "which entity" can be answered by identifiers or names unless one is explicitly requested. Do not prescribe particular output columns for generic requests for details.\n'
       'If the words do not prove an error, or another reading is also acceptable, output exactly: NO_BASIS\n'
       'Otherwise output two lines:\nQUOTE: the exact words copied from the question or conversation that QUERY A does not honor\n'
       'WHY: one or two sentences on what the query returns compared with what those words ask for. Talk only about the query and the question. Do not invent a correct query, a general rule, advice or how to fix it.')
HEDGE = re.compile(r"\b(likely|probably|presumably|perhaps|possibly|might|may|could|seems?|appears?|impl(?:y|ies|ying)|assum\w+|suggests?|intended|expected|correct (?:sql|query)|query b|annotator|reference|gold)\b", re.I)
POSITIVE = re.compile(r'\b(correctly (?:answers|addresses|returns)|does answer|directly answers|matches the question|query (?:is|was) correct)\b', re.I)
ART = re.compile(r'(?i)(\b(WHERE|ON|AND|OR|HAVING)\s+[\w\.]+\s*$)')


def artifact(w):
    return bool(ART.search(w or '') or (re.search(r'(?i)\bis\s+null\b', w or '') and re.search(r'(?i)\bjoin\b', w or '') and not re.search(r'(?i)\bleft\s+join\b', w or '')))


def wide_cover(big, small):
    if big[1] < small[1] or len(big[0]) != len(small[0]) or not small[0]: return False
    cb = [Counter(str(r[i]) for r in big[0]) for i in range(big[1])]; pick = []
    for j in range(small[1]):
        cs = Counter(str(r[j]) for r in small[0]); m = [i for i in range(big[1]) if cb[i] == cs and i not in pick]
        if not m: return False
        pick.append(m[0])
    return Counter(tuple(str(r[i]) for i in pick) for r in big[0]) == Counter(tuple(map(str, r)) for r in small[0])


def norm(s): return ' '.join(re.sub(r"[\"'`]", '', s or '').lower().split())


def main():
    FK = {k for k, v in json.load(open(f'{C3}/gold_fk_sparc.json')).items() if set(v) & {'taut', 'contra'}}
    CR = json.load(open(f'{E}/corrob_sparc.json')); C = Counter(); K = []
    for l in open(f'{D3}/contrast_raw.jsonl', encoding='utf-8'):
        x = json.loads(l); C['来源'] += 1; R = {}
        w, g = run((x['wrong'], x['db'])), run((x['gold'], x['db']))
        if w[1] is None or g[1] is None: C['执行失败'] += 1; continue
        if w[1] and g[1] and (wide_cover(w[1], g[1]) or wide_cover(g[1], w[1])): C['投影子集'] += 1; continue
        a, b = parts(x['wrong']), parts(x['gold'])
        if a and b and all(a[k] == b[k] for k in a if k != 'OUTPUT'): C['只差 OUTPUT'] += 1; continue
        dk = _dk(x['q'], x['gold'])
        if dk in FK: C['D1 外键自等'] += 1; continue
        if dk in CR and CR[dk]['n_ex'] == 0 and CR[dk].get('n_unknown', 0) == 0: C['D2 无复现待审隔离'] += 1; continue
        if artifact(x['wrong']): C['D3 后处理产物'] += 1; continue
        x['_w'], x['_g'] = w[1], g[1]; K.append(x)
    print(f'确定性过滤后 {len(K)};首轮 {sum(not x["prev_q"] for x in K)};{dict(C)}', flush=True)
    from mtsql.llm.client import LLMClient
    from mtsql.config import RunConfig
    from mtsql.gen.prompt import make_prompter
    pr = make_prompter(RunConfig.from_yaml('src/runs/e318t_plan1/config.yaml'))
    llm = LLMClient('Qwen3-8B', f'http://localhost:{os.environ.get("PORT", "8018")}/v1', 'DUMMY', think=False)
    llm.retries = 2
    llm._client = llm._client.with_options(max_retries=0)

    def one(x):
        ctx = '\n'.join(f'Q{k + 1}: {q}' for k, q in enumerate(x['prev_q'])) or '(this is the first question)'
        u = (f'Database schema:\n{pr._pm.get_db_prompt(pr._args, x["db"])}\n\nConversation so far:\n{ctx}\n\nQuestion: {x["q"]}\n\n'
             f'QUERY A: {x["wrong"]}\nIt returned: {prev(x["_w"])}')
        try: r = llm.chat([{'role': 'system', 'content': SYS}, {'role': 'user', 'content': u}], max_tokens=800, think=False)
        except Exception: r = ''
        if '<think>' in (r or '') and '</think>' not in r:
            return x, ''
        return x, re.sub(r'(?is)^.*</think>', '', r or '').strip()

    O = open(f'{E}/contrast2_bank.jsonl', 'w', encoding='utf-8'); A = open(f'{E}/contrast2_raw.jsonl', 'w', encoding='utf-8'); c = Counter()
    with ThreadPoolExecutor(8) as ex:
        for n, (x, t) in enumerate(ex.map(one, K)):
            A.write(json.dumps(dict(key=x['key'], out=t, prompt_version=PROMPT_VERSION), ensure_ascii=False) + '\n'); A.flush()
            q = re.search(r'(?im)^\s*QUOTE\s*:\s*(.+)$', t); y = re.search(r'(?is)^\s*WHY\s*:\s*(.+)', t[q.end():].strip()) if q else None
            if not t: c['无输出'] += 1; continue
            if 'NO_BASIS' in t: c['NO_BASIS'] += 1; continue
            if not q or not y: c['格式不符'] += 1; continue
            qt = q.group(1).strip().strip('"\'“”'); why = ' '.join(y.group(1).split())
            if norm(qt) not in norm(' '.join(x['prev_q'] + [x['q']])): c['引文不在问句里'] += 1; continue
            if RULE.search(why): c['含规则词'] += 1; continue
            if HEDGE.search(why): c['含推测词或提 gold'] += 1; continue
            if POSITIVE.search(why): c['理由反而认可原查询'] += 1; continue
            c['入库'] += 1; c['入库首轮'] += not x['prev_q']
            fu = ' (preceding questions: ' + ' | '.join(x['prev_q']) + ')' if x['prev_q'] else ''
            e = dict(key=x['key'], db=x['db'], prev_q=x['prev_q'], q=x['q'], gold=x['gold'], wrong=x['wrong'], quote=qt, why=why, lesson=why, header=HEADER, prompt_version=PROMPT_VERSION,
                     render=f'- Question: {x["q"]}{fu}\n  Wrong SQL: {x["wrong"]}\n  Why it does not fit this question: on "{qt}": {why}\n  Correct SQL: {x["gold"]}\n')
            O.write(json.dumps(e, ensure_ascii=False) + '\n'); O.flush()
            if n % 200 == 0: print(f'  {n}/{len(K)} {dict(c)}', flush=True)
    print('完成', dict(c), flush=True)


if __name__ == '__main__':
    main()
