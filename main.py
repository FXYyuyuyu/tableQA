import json
import os
import re
import random
import sys
import time
# [NEW] force UTF-8 for stdout/stderr to avoid ASCII codec errors on non-ASCII DB content
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
from eval.evaluation import isValidSQL
from util.arg import main_args
from util.constant import GPT_CHAT_MODELS, GPT_COMPLETION_MODELS
from util.example import Example
from util.gpt import get_response
from util.prompt import PromptMaker


def load_cached_json_file(filename):
    if os.path.exists(filename):
        with open(filename, 'r', encoding='utf-8') as file:
            content = json.load(file)
    else:
        content = {}
    return content


def save_cached_json_file(filename, content):
    with open(filename, 'w', encoding='utf-8') as file:
        json.dump(content, file, ensure_ascii=False, indent=4)


def postprocess(response, args, db_id):
    if args.gpt in GPT_CHAT_MODELS:
        if args.coe:
            start_idx = response.find('So SQL ' + str(args.static + 1) + '-')
            if start_idx >= 0:
                response = response[start_idx:]
            # If the expected pattern is not found, fall through to extract SELECT directly
        start_idx = response.find('SELECT')
        if start_idx < 0:
            start_idx = max(response.find('select'), 0)
        original_sql = response[start_idx:]
        end_idx = original_sql.find('```')
        if end_idx >= 0:
            original_sql = original_sql[:end_idx]
    elif args.gpt in GPT_COMPLETION_MODELS:
        pass
    else:
        raise ValueError(f'unknown GPT model {args.gpt}')
    original_sql = ' '.join(original_sql.replace('==', '=').replace('<>', '!=').strip(';').split())
    original_sql = original_sql.replace('INNER JOIN', 'JOIN').replace('inner join', 'join')
    original_sql = original_sql.replace('LEFT JOIN', 'JOIN').replace('left join', 'join')
    while 1:
        start_idx = original_sql.find('.*')
        if start_idx < 0:
            break
        while start_idx >= 0 and original_sql[start_idx] not in [' ', '(']:
            original_sql = original_sql[:start_idx] + original_sql[start_idx + 1:]
            start_idx -= 1
    sql = original_sql
    while len(sql) > 0 and not isValidSQL(sql, os.path.join(Example.evaluator.db_dir, db_id, db_id + '.sqlite')):
        sql = ' '.join(sql.split()[:-1])
    return sql if len(sql) > 0 else original_sql


# ---- [NEW] swap the final SQL inside a CoE reasoning trace (keep reasoning, update SQL) ----
# Used after a verifier repair so the next turn's history chains from the CORRECTED SQL.
def _embed_corrected_sql(response, corrected_sql, args):
    anchor = response.find('So SQL ' + str(args.static + 1) + '-')
    head = response[:anchor] if anchor >= 0 else ''
    rest = response[anchor:] if anchor >= 0 else response
    sidx = rest.find('SELECT')
    if sidx < 0:
        sidx = rest.find('select')
    if sidx < 0:
        return corrected_sql
    return head + rest[:sidx] + corrected_sql


# ---- [NEW] Error report: parse dev.txt EM/EX fail lines → errors.json ----
def build_error_report(log_path, detailed, dev_txt_path):
    if not os.path.exists(dev_txt_path):
        return
    with open(dev_txt_path, 'r', encoding='utf-8') as f:
        dev_txt = f.read()
    em_fails, ex_fails = set(), set()
    for m in re.finditer(r'EX fail\nid: (\d+)-(\d+)', dev_txt):
        ex_fails.add((int(m.group(1)), int(m.group(2))))
    for m in re.finditer(r'EM fail\nid: (\d+)-(\d+)', dev_txt):
        em_fails.add((int(m.group(1)), int(m.group(2))))
    errors = []
    for dialog_id_str, dialog in detailed.items():
        dialog_id = int(dialog_id_str)
        for turn in dialog['turns']:
            turn_id = turn['turn_id']
            is_em_fail = (dialog_id, turn_id) in em_fails
            is_ex_fail = (dialog_id, turn_id) in ex_fails
            if is_em_fail or is_ex_fail:
                errors.append({
                    'dialog_id': dialog_id,
                    'turn_id': turn_id,
                    'db_id': dialog['db_id'],
                    'utterance': turn['utterance'],
                    'gold': turn['gold'],
                    'pred': turn['pred'],
                    'coe_response': turn.get('coe_response', ''),
                    'history': turn.get('history', []),
                    'em_fail': is_em_fail,
                    'ex_fail': is_ex_fail,
                })
    errors_path = os.path.join(log_path, 'errors.json')
    with open(errors_path, 'w', encoding='utf-8') as f:
        json.dump(errors, f, ensure_ascii=False, indent=2)
    print(f'Error report: {len(errors)} failed turns → {errors_path}')
# ---- [END NEW] ----


def decode(train_dataset, dev_dataset, args, etype='all'):
    prompt_maker = PromptMaker(args=args)
    if not os.path.exists(args.log_path):
        os.makedirs(args.log_path)
    static_shots = prompt_maker.get_static_shots(train_dataset, args)
    pred_filename = os.path.join(args.log_path, 'pred.sql')
    if os.path.exists(pred_filename):
        with open(pred_filename, 'r', encoding='utf-8') as pred_file:
            pred_file_content = pred_file.read()
            cached = pred_file_content.count('\n\n') + 1 if len(pred_file_content) > 0 else 0
        pred_file = open(pred_filename, 'a', encoding='utf-8')
    else:
        cached = 0
        pred_file = open(pred_filename, 'w', encoding='utf-8')
    if args.coe:
        coe_filename = os.path.join(args.log_path, 'coe.json')
        coes = load_cached_json_file(coe_filename)
    # [NEW] detailed per-turn log for error analysis
    detailed_filename = os.path.join(args.log_path, 'detailed.json')
    detailed = load_cached_json_file(detailed_filename)
    # ---- [NEW] verifier setup: prepare V1 schema / V2 value-index / V3 fk_pairs ----
    if args.verify:
        import verifier as vf
        with open(os.path.join('data', args.dataset, 'tables.json'), 'r', encoding='utf-8') as _tf:
            vf_tables = json.load(_tf)
        vf_tables_by_id = {db['db_id']: db for db in vf_tables}
        vf_schema = vf.build_schema_index(vf_tables)      # {db_id: {table: set(cols)}}   (V1)
        vf_fk = vf.build_fk_pairs(vf_tables)              # {db_id: set(frozenset)}        (V3)
        vf_pk = vf.build_pk_cols(vf_tables)              # {db_id: set('t.c')}            (V3 PK-anchor)
        vf_value_cache = {}                               # {db_id: {(t,c): set}} lazy     (V2)
        vf_enabled = tuple(s.strip() for s in args.verifiers.split(',') if s.strip())
        vf_repaired = 0
        print(f'[verify] enabled={vf_enabled} max_rewrites={args.max_rewrites} value_cap={args.verify_value_cap}')
    for i, example in enumerate(dev_dataset):
        if i < cached:
            continue
        if i > 0:
            pred_file.write('\n')
            pred_file.flush()
        db_id, interaction = example['database_id'], []
        if args.coe:
            coes[str(i)] = []
        detailed[str(i)] = {'db_id': db_id, 'turns': []}  # [NEW]
        for j, turn in enumerate(example['interaction']):
            print(f'Decoding example {i}-{j} ...')
            interaction.append({'utterance': turn['utterance']})
            if args.dca:
                prompt_maker.update_db_content_scores(db_id, turn['utterance'], j)
            max_tokens, response = 2000, None  # [FIX] CoE needs more tokens for reasoning trace
            while response is None or response == '':  # [FIX] empty response also retries
                response = get_response(prompt_maker.get_prompt(args, db_id, interaction, static_shots), args, max_tokens)
                max_tokens -= 50
            sql = postprocess(response, args, db_id)
            # ---- [NEW] V1/V2/V3 verify + targeted rewrite on the CoE-SQL output ----
            verify_info = None
            if args.verify:
                schema_db = vf_schema.get(db_id, {})
                fk_db = vf_fk.get(db_id, set())
                if db_id not in vf_value_cache:       # build the value index lazily, once per db
                    _vpath = os.path.join('data', args.dataset, 'database', db_id, db_id + '.sqlite')
                    vf_value_cache[db_id] = (
                        vf.build_value_index_for_db(_vpath, vf_tables_by_id[db_id], args.verify_value_cap)
                        if os.path.exists(_vpath) else {})
                value_db = vf_value_cache[db_id]
                _base_messages = prompt_maker.get_prompt(args, db_id, interaction, static_shots)
                # gen_fn hook -> CoE-SQL LLM call (append targeted feedback to the real prompt, re-decode)
                def gen_fn(rewrite_prompt, wrong_sql, _bm=_base_messages, _db=db_id):
                    msgs = _bm + [
                        {'role': 'assistant', 'content': wrong_sql},
                        {'role': 'user', 'content': rewrite_prompt},
                    ]
                    r = get_response(msgs, args, 2000)
                    return postprocess(r, args, _db) if r else ''
                # exec_fn hook -> sqlite execution (precise schema/syntax error feedback)
                _exec_path = os.path.join(Example.evaluator.db_dir, db_id, db_id + '.sqlite')
                def exec_fn(q, _p=_exec_path):
                    return vf.try_execute(_p, q)
                new_sql, verify_info = vf.repair_sql(
                    sql, gen_fn, schema_db, value_db, fk_db,
                    exec_fn=exec_fn, max_rewrites=args.max_rewrites, enabled=vf_enabled,
                    pk_cols=vf_pk.get(db_id, frozenset()))
                if new_sql and new_sql.strip() and new_sql != sql:
                    response = _embed_corrected_sql(response, new_sql, args)  # keep trace, swap SQL
                    sql = new_sql
                    vf_repaired += 1
            if args.coe:
                interaction[-1]['query'] = response
                coes[str(i)].append({
                    'question': turn['utterance'],
                    'gold': turn['query'],
                    'coe': response
                })
                save_cached_json_file(coe_filename, coes)
            else:
                interaction[-1]['query'] = sql
            # [NEW] per-turn detail: utterance / gold / pred / CoE reasoning / history
            detailed[str(i)]['turns'].append({
                'turn_id': j,
                'utterance': turn['utterance'],
                'gold': turn['query'],
                'pred': sql,
                'coe_response': response if args.coe else '',
                'history': [{'utterance': example['interaction'][k]['utterance'],
                              'gold': example['interaction'][k]['query']}
                             for k in range(j)],
                'verify': verify_info,  # [NEW] verifier trace (None when --verify is off)
            })
            save_cached_json_file(detailed_filename, detailed)  # [NEW]
            pred_file.write((sql if sql.strip() else 'SELECT *') + '\n')
            pred_file.flush()
    pred_file.close()
    if args.verify:  # [NEW] how many turns the verifier actually rewrote
        print(f'[verify] repaired turns: {vf_repaired}')
    dev_txt_path = os.path.join(args.log_path, 'dev.txt')
    result = Example.evaluator.accuracy(pred_filename, dev_dataset, dev_txt_path, etype=etype)
    build_error_report(args.log_path, detailed, dev_txt_path)
    return result


args = main_args()
random.seed(args.seed)
Example.configuration(args.dataset)
start_time = time.time()
train_dataset = Example.load_dataset(args.dataset, 'train')
dev_dataset = Example.load_dataset(args.dataset, 'dev')
# [NEW] support running on a subset of dev examples for quick iteration
if args.max_examples > 0:
    dev_dataset = dev_dataset[:args.max_examples]
print(f'Dataset size: train -> {len(train_dataset):d}, dev -> {len(dev_dataset):d} ;')
print(f'Load dataset finished, cost {time.time() - start_time:.4f}s ;')
Example.use_database_testsuite()
print('Start evaluating dev dataset on testsuite database ...')
start_time = time.time()
dev_em_acc, dev_ex_acc = decode(train_dataset, dev_dataset, args)
print(f'Evaluation costs {time.time() - start_time:.2f}s, Dev EM/EXT acc: {dev_em_acc:.4f}/{dev_ex_acc:.4f} ;')
