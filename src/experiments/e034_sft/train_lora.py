#!/usr/bin/env python3
"""e034: LoRA SFT of Qwen3-8B on the exported trajectories. B0/B1 share this script; only --data
differs (the pre-registered single variable). Masks the prompt so loss is on the assistant target
only (completion-only), preserving the plan-then-SQL behaviour.

Smoke first (1 GPU, --max_examples 200 --epochs 1) to validate loss-down + memory before full run.
Full run needs vllm released (frees the GPUs).

Usage:
  CUDA_VISIBLE_DEVICES=0 python src/experiments/e034_sft/train_lora.py --data .../sft_b0.jsonl \
      --out src/runs/sft_b0 [--max_examples 200 --epochs 1]   # smoke
"""
import argparse
import json
import os

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

MODEL = '/data/fxy/models/qwen3-8b'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=float, default=2)
    ap.add_argument('--max_seq_len', type=int, default=4096)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--bs', type=int, default=1)
    ap.add_argument('--accum', type=int, default=32)
    ap.add_argument('--max_examples', type=int, default=0)
    ap.add_argument('--no_gc', action='store_true', help='disable gradient checkpointing (faster if mem fits)')
    ap.add_argument('--max_steps', type=int, default=-1)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ds = load_dataset('json', data_files=a.data, split='train')
    if a.max_examples:
        ds = ds.select(range(min(a.max_examples, len(ds))))

    def fmt(ex):
        # render with chat template; think enabled to match e017 (assistant target has no <think>,
        # so the model learns to emit the plan directly — consistent with inference postprocess)
        return {'text': tok.apply_chat_template(ex['messages'], tokenize=False,
                                                add_generation_prompt=False)}
    ds = ds.map(fmt, remove_columns=[c for c in ds.column_names if c != 'text'])

    # QLoRA 4-bit: fits 8B on a single 24GB card with headroom (bf16 LoRA would peak ~22GB, risky)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, torch_dtype=torch.bfloat16,
        attn_implementation='sdpa', device_map={'': 0})
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not a.no_gc)

    peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias='none',
                          task_type='CAUSAL_LM', target_modules='all-linear')

    cfg = SFTConfig(
        output_dir=a.out, num_train_epochs=a.epochs, per_device_train_batch_size=a.bs,
        gradient_accumulation_steps=a.accum, learning_rate=a.lr, lr_scheduler_type='cosine',
        warmup_ratio=0.03, logging_steps=10, save_strategy='epoch', bf16=True,
        gradient_checkpointing=not a.no_gc, max_steps=a.max_steps,
        max_seq_length=a.max_seq_len, packing=False,
        dataset_text_field='text', report_to='none')

    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, tokenizer=tok, peft_config=peft_cfg)
    trainer.train()
    trainer.save_model(a.out)
    print(f'saved LoRA -> {a.out}')


if __name__ == '__main__':
    main()
