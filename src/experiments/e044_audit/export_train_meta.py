#!/usr/bin/env python3
"""Item 3 remainder: full prompt render + label mask, length dist + truncation rate, train/dev DB
split, LoRA/optim config. Usage: PYTHONPATH=src:. python src/experiments/e044_audit/export_train_meta.py
"""
import json
import os
import statistics as st

OUT = 'docs/audit_export'
TOK = '/data/fxy/models/qwen3-8b'
CORPORA = {
    'SQL_only_SFT_B0': 'src/experiments/e034_sft/data/sft_b0.jsonl',
    'predicted_history_SFT_B1': 'src/experiments/e034_sft/data/sft_b1.jsonl',
    'think_predhist_SFT_APTHINK': 'src/experiments/e041_think_star/A-P-THINK.jsonl',
    'cascade_recovery_e043': 'src/experiments/e043_cascade/corpus.jsonl',
}


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK)

    def seqlen(ex):
        msgs = ex['messages']
        tgt = ex.get('target') or ex.get('completion') or ''
        p = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs + [{'role': 'assistant', 'content': tgt}], tokenize=True)
        return len(p), len(full)

    meta = {'lora_optim': {
        'base_model': TOK, 'quantization': '4-bit nf4 (train) / bf16-stream (RAM-constrained)',
        'lora_rank': 16, 'lora_alpha': 32, 'lora_dropout': 0.05, 'target_modules': 'all-linear',
        'trainable_params': '43,646,976 (0.53%)', 'lr': 1e-4, 'lr_scheduler': 'cosine',
        'warmup_ratio': 0.03, 'per_device_batch': 1, 'grad_accum': 32, 'effective_batch': 32,
        'epochs': 2, 'loss': 'completion-only (prompt masked to -100)'},
        'corpora': {}}

    for name, path in CORPORA.items():
        if not os.path.exists(path):
            continue
        rows = [json.loads(l) for l in open(path, encoding='utf-8')]
        # some corpora use 'messages'+'target'; sft_b0/b1 may use 'messages' only (chat) — handle both
        lens = []
        for r in rows[:2000]:
            try:
                if 'messages' in r:
                    _, f = seqlen(r)
                    lens.append(f)
            except Exception:
                pass
        if lens:
            lens.sort()
            meta['corpora'][name] = {
                'n_examples': len(rows), 'measured': len(lens),
                'full_seq_tokens': {'p50': lens[len(lens) // 2], 'p90': lens[int(.9 * len(lens))],
                                    'max': max(lens)},
                'trunc_rate@3072': round(sum(l > 3072 for l in lens) / len(lens), 3),
                'trunc_rate@4096': round(sum(l > 4096 for l in lens) / len(lens), 3)}
        else:
            meta['corpora'][name] = {'n_examples': len(rows), 'note': 'not messages/target format'}

    # train/dev DB split
    tr = json.load(open('data/sparc/train.json'))
    dv = json.load(open('data/sparc/dev.json'))
    tr_db = {d['database_id'] for d in tr}
    dv_db = {d['database_id'] for d in dv}
    meta['db_split'] = {'train_dialogs': len(tr), 'dev_dialogs': len(dv),
                        'train_dbs': len(tr_db), 'dev_dbs': len(dv_db),
                        'db_overlap': sorted(tr_db & dv_db), 'cross_db': len(tr_db & dv_db) == 0}

    json.dump(meta, open(f'{OUT}/train_meta.json', 'w'), indent=2, ensure_ascii=False)

    # full render + label mask for ONE e043 recovery example
    ex = next(json.loads(l) for l in open('src/experiments/e043_cascade/corpus.jsonl')
              if json.loads(l).get('kind') == 'recovery')
    msgs = ex['messages']
    p_ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    full_ids = tok.apply_chat_template(msgs + [{'role': 'assistant', 'content': ex['target']}], tokenize=True)
    labels = [-100] * len(p_ids) + full_ids[len(p_ids):]
    with open(f'{OUT}/rendered_example_with_mask.txt', 'w', encoding='utf-8') as f:
        f.write(f"# e043 RECOVERY example [{ex['dialog_id']}-{ex['turn_id']}] kind={ex['kind']}\n")
        f.write(f"# prompt tokens={len(p_ids)} (labels=-100, MASKED) | target tokens={len(full_ids)-len(p_ids)} (labels=ids, LOSS)\n\n")
        f.write("===== FULL RENDERED PROMPT (chat template, add_generation_prompt=True) =====\n")
        f.write(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        f.write("\n\n===== TARGET (only these tokens get loss) =====\n")
        f.write(ex['target'])
        f.write(f"\n\n===== LABEL MASK: first {len(p_ids)} labels = -100 (prompt), "
                f"remaining {len(full_ids)-len(p_ids)} = target token ids =====\n")
        f.write(f"labels[:{len(p_ids)}] = -100  (masked prompt/history/demos/schema)\n")
        f.write(f"labels[{len(p_ids)}:{len(full_ids)}] = {full_ids[len(p_ids):len(p_ids)+15]}... (target)\n")

    print(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f'\nwrote {OUT}/train_meta.json + {OUT}/rendered_example_with_mask.txt')


if __name__ == '__main__':
    main()
