"""Run configuration: one small yaml per experiment (snapshotted into the run dir)."""
import os
from dataclasses import dataclass, field, asdict

import yaml

from mtsql.common import REPO_ROOT


@dataclass
class RunConfig:
    run_name: str = 'dev'
    dataset: str = 'sparc'                    # sparc | cosql
    split: str = 'dev'                        # dev | train (train: error mining; official eval skipped)
    model: str = 'deepseek-v4-pro'
    base_url: str = 'https://api.deepseek.com'
    api_key_env: str = 'DEEPSEEK_API_KEY'     # env var holding the key (never store keys in yaml)
    prompt_mode: str = 'coe_wrap'             # coe_wrap (legacy parity) | structured (M1)
    proj_conv: bool = False                   # H2 projection-convention rules
    proj_conv_mode: str = 'full'              # full | conservative (H2b, inferior — kept for ablation)
    value_snap: bool = False                  # e003 deterministic literal case-snap backstop
    structured_demos: bool = False            # e004 few-shot format demos for weak models
    multiplicity_rule: bool = False           # e007 2nd convention family: DEAD (-1.2pp), keep off
    history_mode: str = 'response'            # e008a: 'response' | 'state' (SQLState summary blocks)
    component_edit: bool = False              # e008b: binding DECISION/EDITS -> assembler realizes SQL
    slot_value: bool = False                  # L1 (e010): execution-grounded value-domain slot repair
    n_candidates: int = 1                     # e011: online within-turn K-candidate oracle probe
    cand_temperature: float = 0.8
    transition_k: int = 0                     # e008c': # train-gold transition examples to retrieve
    transition_iso: bool = False              # Rose-SQL C2: Role-State isomorphism filter on retrieval
    transition_reasoning: bool = False        # C: inject Role-State reasoning trace in retrieved demos
    transition_embed: bool = False            # Rose-SQL B: bge semantic Sim retrieval (vs token overlap)
    transition_hybrid: bool = False           # e059: BM25 lexical recall -> embedding rerank (hybrid)
    transition_bm25: bool = False             # e063: pure BM25 lexical ranking (no rerank)
    transition_derive: bool = False           # e060: render derivation trace (prev-SQL -> cur-SQL)
    transition_skeleton: bool = False         # e062 mechanism A: skeleton-only demos (no lexical)
    transition_turnaware: bool = False        # e065: turn-0 gets single-turn demos (no "Previous SQL")
    transition_prevq: bool = False            # e066: show Previous question in transition demos
    transition_firstop: str = ''                # e072-73: '' | 'hard' (bucket) | 'soft' (op bonus in ranking)
    transition_formbonus: float = 0.0         # e075: question-form bonus (projection-convention analogy)
    history_nothink: bool = False             # e079: strip <think> from carried history (keep structured block)
    soft_shape: bool = False                  # e065: SOFT shape hint (norm not constraint) + retrieval
    rolestate: bool = False                   # Rose-SQL C1: role-based linking + Role-State blueprint
    query_plan: bool = False                  # e043: divide-and-conquer entity/relation/operation plan
    skeleton: bool = False                    # e053: skeleton-first (structure planning before fill)
    think: bool = False                       # Qwen3 long-chain reasoning (attacks 67% interpretation core)
    schema_mode: str = 'ddl'                  # ddl (legacy DDL + 3 scored rows) | mschema (e029: M-Schema)
    online_repair: bool = False               # e030: R1/R2 constraint repair BEFORE history commit
                                              # (post-hoc +0.58pp never touched the cascade, 2.75x)
    history_repair: bool = False              # e030b: ALSO patch the carried response's final SQL
                                              # line -> repairs become visible to downstream turns
    schema_prune: str = ''                     # e042 layer-B: '' off | 'oracle' (gold tables, ceiling) | 'heuristic'
    history_source: str = 'predicted'         # predicted (causal, deploy口径) | gold (teacher forcing,
                                              # 对标 MTSQL-R1 默认表口径; history = gold SQL rendered as plan)
    max_dialogs: int = 0                      # 0 = all dev dialogs
    max_tokens: int = 2000
    # Dialogs are independent (only turns within one are sequential via predicted history), so we
    # generate them concurrently. Serial runs pinned vllm at batch-size 1 = 10.9 s/turn while the
    # GPU idled; 16 workers -> 1.68 s/turn (6.5x) with per-request latency barely moving
    # (10.9->12.7s). Set 1 for bit-comparable reruns of pre-2026-07-14 serial results.
    n_workers: int = 16
    # coe_wrap: reuse a previous run's cached few-shot block (shot.bin) to avoid regenerating
    # edit reasons via API and to keep prompts comparable across runs
    reuse_shots_from: str = ''
    out_root: str = 'src/runs'                # run outputs live under src/ with the new code

    @property
    def run_dir(self):
        return os.path.join(REPO_ROOT, self.out_root, self.run_name)

    @property
    def api_key(self):
        return os.environ.get(self.api_key_env, '') or 'x'   # local vllm accepts any key

    @classmethod
    def from_yaml(cls, path, **overrides):
        with open(path, encoding='utf-8') as f:
            raw = yaml.safe_load(f) or {}
        raw.update({k: v for k, v in overrides.items() if v is not None})
        known = {f_.name for f_ in cls.__dataclass_fields__.values()}
        unknown = set(raw) - {f_ for f_ in known}
        if unknown:
            raise ValueError(f'unknown config keys: {unknown}')
        return cls(**raw)

    def snapshot(self):
        os.makedirs(self.run_dir, exist_ok=True)
        with open(os.path.join(self.run_dir, 'config.yaml'), 'w', encoding='utf-8') as f:
            yaml.safe_dump(asdict(self), f, allow_unicode=True, sort_keys=False)
