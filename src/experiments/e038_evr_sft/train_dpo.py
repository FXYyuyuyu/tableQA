#!/usr/bin/env python3
"""Same-State DPO on top of B0 (SQL-SFT warm-start). Targets the CASCADE TAX (the real gap: B0
gold-H 73.40 ≈ Rose-SQL pred-H 72.73, but B0 pred-H 64.34 = -9pp cascade). Chosen=gold, rejected=
model's real wrong SQL, prompt=polluted state — trains the model to prefer gold under its OWN error
history. Reference = B0 (adapter disabled), so DPO improves on top of B0 with B0 as the KL anchor.

Base = merged B0 (gold-H 73.40). QLoRA 4-bit + fresh LoRA; precompute_ref_log_probs to fit 24GB.
Usage: CUDA_VISIBLE_DEVICES=1 python src/experiments/e038_evr_sft/train_dpo.py \
   --data src/experiments/e038_evr_sft/data/dpo_pairs.jsonl --out src/runs/dpo_b0
"""
import argparse
import json
import os

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import DPOTrainer, DPOConfig

BASE = '/data/fxy/models/b0_e2_merged'   # the SQL-SFT model (gold-H 73.40) = warm-start + reference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--beta', type=float, default=0.1)
    ap.add_argument('--lr', type=float, default=5e-6)
    ap.add_argument('--epochs', type=float, default=2)
    ap.add_argument('--accum', type=int, default=16)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if tok.bos_token_id is None:   # Qwen3 has no BOS; trl prepends bos_token_id -> [None]+ids crashes
        tok.bos_token_id = tok.convert_tokens_to_ids('<|im_start|>')  # = templated prompt's first token

    rows = [json.loads(l) for l in open(a.data, encoding='utf-8')]
    def to_str(ex):
        prompt = tok.apply_chat_template(ex['prompt'], tokenize=False, add_generation_prompt=True)
        return {'prompt': prompt, 'chosen': ex['chosen'], 'rejected': ex['rejected']}
    prepped=[to_str(r) for r in rows]
    def toklen(x): return len(tok(x)['input_ids'])
    kept=[e for e in prepped if toklen(e['prompt'])+max(toklen(e['chosen']),toklen(e['rejected']))<=2048]
    ds = Dataset.from_list(kept)
    print(f'{len(ds)}/{len(prepped)} DPO pairs (filtered {len(prepped)-len(kept)} over-length)')

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, quantization_config=bnb, torch_dtype=torch.bfloat16,
        attn_implementation='sdpa', device_map={'': 0})
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias='none',
                          task_type='CAUSAL_LM', target_modules='all-linear')

    cfg = DPOConfig(
        output_dir=a.out, num_train_epochs=a.epochs, per_device_train_batch_size=1,
        gradient_accumulation_steps=a.accum, learning_rate=a.lr, lr_scheduler_type='cosine',
        warmup_ratio=0.05, logging_steps=10, save_strategy='epoch', bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        max_length=2048, max_prompt_length=2000, report_to="none",
        precompute_ref_log_probs=True)

    trainer = DPOTrainer(model=model, ref_model=None, args=cfg, beta=a.beta,
                         train_dataset=ds, tokenizer=tok, peft_config=peft_cfg)

    # trl 0.9.6 x transformers 4.57 skew: trl's get_batch_samples(model,batch) [for generate_during_eval,
    # which is OFF] shadows transformers' training-loop get_batch_samples(epoch_iterator,num_batches,device).
    # Restore the transformers signature (generate_during_eval unused here).
    import types
    def _gbs(self, epoch_iterator, num_batches, device):
        bs = []
        for _ in range(num_batches):
            try: bs.append(next(epoch_iterator))
            except StopIteration: break
        return bs, self._get_num_items_in_batch(bs, device)
    trainer.get_batch_samples = types.MethodType(_gbs, trainer)

    # same skew: transformers 4.57 passes num_items_in_batch to compute_loss; trl 0.9.6 doesn't accept it.
    _orig_cl = trainer.compute_loss
    def _cl(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        return _orig_cl(model, inputs, return_outputs=return_outputs)
    trainer.compute_loss = types.MethodType(_cl, trainer)

    # same skew: transformers 4.57 _maybe_log_save_evaluate calls self.log(logs, start_time);
    # trl 0.9.6 DPOTrainer.log(self, logs) takes only logs (it merges stored_metrics then super().log).
    _orig_log = trainer.log
    def _log(self, logs, start_time=None):
        return _orig_log(logs)
    trainer.log = types.MethodType(_log, trainer)

    trainer.train()
    trainer.save_model(a.out)
    print(f'saved DPO LoRA -> {a.out}')


if __name__ == '__main__':
    main()
