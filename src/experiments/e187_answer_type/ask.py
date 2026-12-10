#!/usr/bin/env python3
"""e187:让模型只读问句(含此前问句,不给任何 SQL / 候选)回答关于答案类型的几个简单问题(用户第 5 点)。
输出 JSON:form ∈ {list, count, single_value, per_group};rows ∈ {all, top1, topk};order ∈ {none, ascending, descending};
show ∈ {all_info, specific};每项可答 unsure。结果写 answers_<split>_<mode>.jsonl(可续跑)。
用法:python ask.py <split> [think|nothink]"""
import json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.llm.client import LLMClient
from mtsql.data.loader import load_dialogues

OUT = 'src/experiments/e187_answer_type'
SYS = ("You read questions that a user asks a database in a conversation. You do NOT write SQL. For the LAST question, "
       "taking the earlier questions into account, answer short questions about what the answer should look like.\n"
       "stat: 'yes' if the answer itself is a statistic computed over several rows - a count ('how many'), or a sum / average / "
       "maximum / minimum of some values; 'no' if the answer shows stored values of items (names, attributes, records), even "
       "when the items are chosen by a count or by being the highest or lowest (e.g. 'which party has the most people' -> no; "
       "'what is the country of this address' -> no; 'what is the highest score' -> yes).\n"
       "count: if stat is 'yes', 'yes' if the statistic is a count, otherwise 'no'; if stat is 'no', answer 'no'.\n"
       "per_group: 'yes' if the answer gives a separate statistic for each group (e.g. 'for each X, how many ...', 'the average "
       "age of each department'); otherwise 'no'.\n"
       "rows: 'all' = every matching row; 'top1' = only the single highest / lowest / most / least one; 'topk' = the top or "
       "bottom N for some N > 1.\n"
       "order: 'none' if the user does not ask for a sorted result; otherwise 'ascending' or 'descending'.\n"
       "show: 'all_info' if the user asks for the items themselves or all their information / details (e.g. 'what are the X', "
       "'show all X', 'list the X'); 'specific' if the user names particular attributes to show.\n"
       "Answer 'unsure' for an item only if the question really does not say. Output only one line of JSON, e.g. "
       '{"stat": "no", "count": "no", "per_group": "no", "rows": "all", "order": "none", "show": "specific"}')


def items(split):
    D = load_dialogues('sparc', split)
    if split == 'train':
        ids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json')); D = [D[i] for i in ids]
    for i, d in enumerate(D):
        qs = [t['utterance'] for t in d['interaction']]
        for j in range(len(qs)):
            yield (str(i), j), qs[:j], qs[j]


def parse(txt):
    m = re.search(r'\{.*?\}', re.sub(r'(?s)<think>.*?</think>', '', txt or ''), re.S)
    try: return json.loads(m.group(0)) if m else None
    except Exception: return None


def main():
    split = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else 'nothink'
    path = f'{OUT}/answers_{split}_{mode}_v2.jsonl'
    done = set()
    if os.path.exists(path):
        for l in open(path, encoding='utf-8'): done.add(tuple(json.loads(l)['key']))
    llm = LLMClient('Qwen3-8B', 'http://localhost:8017/v1', 'DUMMY', think=(mode == 'think'))
    todo = [x for x in items(split) if x[0] not in done]
    print(f'{split} {mode}:待问 {len(todo)}', flush=True)

    def one(x):
        k, prev, q = x
        conv = '\n'.join(f'Q{i + 1}: {p}' for i, p in enumerate(prev)) or '(none - this is the first question)'
        user = f'Earlier questions:\n{conv}\n\nLast question: {q}'
        try: r = llm.chat([{'role': 'system', 'content': SYS}, {'role': 'user', 'content': user}],
                          max_tokens=3000 if mode == 'think' else 160, think=(mode == 'think'))
        except Exception: r = ''
        return k, q, parse(r), r[-400:] if r else ''
    with open(path, 'a', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=32) as ex:
        for i, (k, q, a, r) in enumerate(ex.map(one, todo)):
            f.write(json.dumps(dict(key=list(k), q=q, ans=a, raw=r), ensure_ascii=False) + '\n'); f.flush()
    print('完成', flush=True)


if __name__ == '__main__':
    main()
