"""OpenAI-compatible chat client: deepseek / local vllm (Qwen3) / anything with /v1.

Hard-won environment lessons baked in:
  * localhost endpoints must bypass HTTP(S)_PROXY (a local proxy turned our POSTs into 502s);
  * Qwen3 defaults to thinking mode (<think>...) which breaks the CoE output format and is 10x
    slower — always pass enable_thinking=False for Qwen models;
  * providers occasionally return empty content — the caller retries with shrinking max_tokens
    (legacy-compatible behaviour, see pipeline.runner).
"""
import os
import time

import openai


class LLMClient:
    def __init__(self, model, base_url, api_key, retries=8, backoff=6, think=False):
        self.model = model
        self.retries = retries
        self.backoff = backoff
        self.think = think                # Qwen3: enable long-chain-of-thought (default off = fast)
        if 'localhost' in (base_url or '') or '127.0.0.1' in (base_url or ''):
            os.environ.setdefault('NO_PROXY', 'localhost,127.0.0.1')
            os.environ.setdefault('no_proxy', 'localhost,127.0.0.1')
        kw = {'api_key': api_key}
        if base_url:
            kw['base_url'] = base_url
        self._client = openai.OpenAI(**kw)

    def sample(self, messages, n=8, max_tokens=2000, temperature=0.8, top_p=0.95):
        """n diverse completions from ONE committed context (concurrent single calls; vllm-friendly)."""
        from concurrent.futures import ThreadPoolExecutor
        def one(_):
            return self.chat(messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p)
        with ThreadPoolExecutor(max_workers=min(n, 8)) as pool:
            return list(pool.map(one, range(n)))

    def chat(self, messages, max_tokens=2000, temperature=0.0, top_p=1, think=None):
        # think=None -> use client default; pass think=False for fast no-CoT calls (e042 schema pruner)
        use_think = self.think if think is None else think
        kwargs = dict(model=self.model, messages=messages, max_tokens=max_tokens,
                      temperature=temperature, top_p=top_p)
        if str(self.model).lower().startswith('qwen'):
            kwargs['extra_body'] = {'chat_template_kwargs': {'enable_thinking': bool(use_think)}}
        last = None
        for attempt in range(self.retries):
            try:
                r = self._client.chat.completions.create(**kwargs)
                return r.choices[0].message.content or ''
            except Exception as e:            # rate limits / transient network — retry
                last = e
                time.sleep(self.backoff * (attempt + 1))
        raise RuntimeError(f'LLM call failed after {self.retries} retries: {last}')
