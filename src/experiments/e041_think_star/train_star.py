#!/usr/bin/env python3
"""e041 think-STaR-SFT trainer. Explicit COMPLETION-ONLY masking: loss is computed ONLY on the final
assistant target (the think+SQL), NOT on the prompt (system/demos/schema/carried-history). This is
essential for the multi-turn think corpus — the prompt already contains prior-turn <think> responses
(carried history); training on those would waste capacity and double-count. Same trainer for all 3
arms (A-P-THINK / A-P-SQL / A-G-THINK) so the ablation is fair.

Base = bare Qwen3-8B (NOT B0). QLoRA 4-bit r16 all-linear. max_seq 4096 (Stage-A card: keeps 97%).

Usage: CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python \
   src/experiments/e041_think_star/train_star.py --data src/experiments/e041_think_star/A-P-THINK.jsonl \
   --out src/runs/star_apthink
"""
import argparse
import json
import os
import types

import torch
from datasets import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainingArguments)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL = '/data/fxy/models/qwen3-8b'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=float, default=2)
    ap.add_argument('--max_seq', type=int, default=4096)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--accum', type=int, default=32)
    ap.add_argument('--max_examples', type=int, default=0)
    ap.add_argument('--load_bf16', action='store_true',
                    help='load base in bf16 streamed to GPU (low CPU-RAM peak) instead of 4-bit; '
                         'use when CPU RAM is constrained (4-bit staging spikes ~15GB RAM)')
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = [json.loads(l) for l in open(a.data, encoding='utf-8')]
    if a.max_examples:
        rows = rows[:a.max_examples]

    # explicit completion masking: labels = -100 for prompt, target ids for the final assistant turn
    feats, dropped = [], 0
    for ex in rows:
        prompt_ids = tok.apply_chat_template(ex['messages'], tokenize=True, add_generation_prompt=True)
        full_ids = tok.apply_chat_template(
            ex['messages'] + [{'role': 'assistant', 'content': ex['target']}],
            tokenize=True, add_generation_prompt=False)
        if len(full_ids) > a.max_seq:
            dropped += 1
            continue
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
        feats.append({'input_ids': full_ids, 'labels': labels,
                      'attention_mask': [1] * len(full_ids)})
    print(f'{len(feats)} train examples ({dropped} dropped > {a.max_seq} tokens)')
    ds = Dataset.from_list(feats)

    def collate(batch):
        m = max(len(b['input_ids']) for b in batch)
        pid = tok.pad_token_id
        out = {'input_ids': [], 'labels': [], 'attention_mask': []}
        for b in batch:
            pad = m - len(b['input_ids'])
            out['input_ids'].append(b['input_ids'] + [pid] * pad)
            out['labels'].append(b['labels'] + [-100] * pad)
            out['attention_mask'].append(b['attention_mask'] + [0] * pad)
        return {k: torch.tensor(v) for k, v in out.items()}

    if a.load_bf16:               # bf16 streamed to GPU: low CPU-RAM peak (avoids 4-bit staging OOM)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
            device_map={'': 0}, low_cpu_mem_usage=True)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()
    else:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                 bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, quantization_config=bnb, torch_dtype=torch.bfloat16,
            attn_implementation='sdpa', device_map={'': 0})
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias='none',
                          task_type='CAUSAL_LM', target_modules='all-linear')
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=a.out, num_train_epochs=a.epochs, per_device_train_batch_size=1,
        gradient_accumulation_steps=a.accum, learning_rate=a.lr, lr_scheduler_type='cosine',
        warmup_ratio=0.03, logging_steps=10, save_strategy='epoch', bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        report_to='none', remove_unused_columns=False)

    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=collate)

    # transformers 4.57 x env skew guards (same as DPO): log() 2-arg, compute_loss num_items kwarg
    _ol = trainer.log
    def _log(self, logs, start_time=None):
        try:
            return _ol(logs, start_time)
        except TypeError:
            return _ol(logs)
    trainer.log = types.MethodType(_log, trainer)

    trainer.train()
    trainer.save_model(a.out)
    print(f'saved STaR LoRA -> {a.out}')


if __name__ == '__main__':
    main()
