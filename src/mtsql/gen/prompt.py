"""Prompt builders.

coe_wrap  — parity mode: delegates to the frozen legacy PromptMaker (CoE edit-chain few-shot,
            FK-annotated DDL + content rows). Guarantees byte-identical prompts to the measured
            baseline (SParC TS 66.4 / +H2 69.5), so M0 validates OUR plumbing, not a new prompt.
            This module and evaluation.official are the ONLY two places allowed to import legacy.
structured— M1 slot: own structured-plan output format (gated: must beat coe_wrap(+H2) before
            adoption; see experiments/ registry).
"""
import os
import shutil
from types import SimpleNamespace

from mtsql.common import REPO_ROOT, bootstrap_paths


class CoeWrapPrompter:
    def __init__(self, cfg):
        bootstrap_paths()
        from util.prompt import PromptMaker          # legacy (frozen)
        from util.example import Example             # legacy (frozen)
        self._args = SimpleNamespace(
            dataset=cfg.dataset, api_doc=False, pf='eot', content=3, dca=False,
            db=4, shot_per_db=4, static=16, coe=True, seed=42,
            gpt=cfg.model, api_key=cfg.api_key, base_url=cfg.base_url,
            proj_conv=cfg.proj_conv, proj_conv_mode=cfg.proj_conv_mode,
            log_path=cfg.run_dir)
        Example.configuration(cfg.dataset)
        # reuse the cached few-shot block (incl. LLM-generated edit reasons): keeps prompts
        # comparable across runs and avoids extra API calls
        if cfg.reuse_shots_from:
            src = os.path.join(REPO_ROOT, cfg.reuse_shots_from, 'shot.bin')
            dst = os.path.join(cfg.run_dir, 'shot.bin')
            if os.path.exists(src) and not os.path.exists(dst):
                os.makedirs(cfg.run_dir, exist_ok=True)
                shutil.copy(src, dst)
        train = Example.load_dataset(cfg.dataset, 'train')
        self._pm = PromptMaker(self._args)
        self._shots = self._pm.get_static_shots(train, self._args)
        self.static = self._args.static                    # CoE numbering anchor ("So SQL 17-1")

    def build(self, db_id, interaction):
        """interaction: [{'utterance', 'query'?}...] with the LAST item = current question."""
        return self._pm.get_prompt(self._args, db_id, interaction, self._shots)


def make_prompter(cfg):
    if cfg.prompt_mode == 'coe_wrap':
        return CoeWrapPrompter(cfg)
    if cfg.prompt_mode == 'structured':
        from mtsql.gen.structured import StructuredPrompter
        return StructuredPrompter(cfg)
    if cfg.prompt_mode == 'plain':
        from mtsql.gen.plain_prompt import PlainPrompter
        return PlainPrompter(cfg)
    if cfg.prompt_mode == 'frame':
        from mtsql.gen.frame_prompt import FramePrompter
        return FramePrompter(cfg)
    raise NotImplementedError(f'prompt_mode={cfg.prompt_mode}')
