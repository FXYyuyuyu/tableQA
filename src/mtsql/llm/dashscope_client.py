"""DashScope (Aliyun Bailian) OpenAI-compatible client for Qwen3-8B, drop-in for LLMClient.chat.
Key difference vs local vLLM: think mode requires STREAM calls (`enable_thinking` only supports stream),
and reasoning is returned in a separate `reasoning_content` field (not inline <think>...</think>).
The returned string mimics the local format: '<think>{reasoning}</think>\\n{content}' so the existing
structured_postprocess / parsers work unchanged."""
import os
import time

from openai import OpenAI

DASHSCOPE_BASE = 'https://dashscope.aliyuncs.com/compatible-mode/v1'


class DashScopeClient:
    def __init__(self, model='qwen3-8b', api_key=None, retries=6, backoff=5, think=False):
        self.model = model
        self.think = think
        self.retries = retries
        self.backoff = backoff
        self._c = OpenAI(api_key=api_key or os.environ.get('DASHSCOPE_API_KEY'), base_url=DASHSCOPE_BASE)

    def chat(self, messages, max_tokens=2000, temperature=0.0, top_p=1, think=None):
        use_think = self.think if think is None else think
        last = None
        for attempt in range(self.retries):
            try:
                if use_think:
                    stream = self._c.chat.completions.create(
                        model=self.model, messages=messages, max_tokens=max_tokens,
                        temperature=temperature, top_p=top_p, stream=True,
                        extra_body={'enable_thinking': True})
                    reasoning, content = '', ''
                    for chunk in stream:
                        if not chunk.choices:
                            continue
                        d = chunk.choices[0].delta
                        if getattr(d, 'reasoning_content', None):
                            reasoning += d.reasoning_content
                        if getattr(d, 'content', None):
                            content += d.content
                    return (f'<think>{reasoning}</think>\n{content}') if reasoning else content
                else:
                    r = self._c.chat.completions.create(
                        model=self.model, messages=messages, max_tokens=max_tokens,
                        temperature=temperature, top_p=top_p,
                        extra_body={'enable_thinking': False})
                    return r.choices[0].message.content or ''
            except Exception as e:
                last = e
                time.sleep(self.backoff * (attempt + 1))
        raise last
