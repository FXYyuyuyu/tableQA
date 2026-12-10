"""OpenAI-compatible chat client: deepseek / local vllm (Qwen3) / anything with /v1.

Hard-won environment lessons baked in:
  * localhost endpoints must bypass HTTP(S)_PROXY (a local proxy turned our POSTs into 502s);
  * Qwen3 defaults to thinking mode (<think>...) which breaks the CoE output format and is 10x
    slower — always pass enable_thinking=False for Qwen models;
  * providers occasionally return empty content — the caller retries with shrinking max_tokens
    (legacy-compatible behaviour, see pipeline.runner).
"""
import os
import re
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
        kw = {'api_key': api_key, 'timeout': float(os.environ.get('LLM_TIMEOUT', '300'))}   # e257:挂起请求 300s 超时后重试(默认 600s×8 次会卡 80 分钟)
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

    _OSS_TOK = None
    import threading as _th
    _OSS_LOCK = _th.Lock()

    def _oss_final(self, messages, max_tokens, temperature, top_p):
        """e257:gpt-oss 的"非思考"= 按模型自带 chat 模板渲染,生成提示后直接接 final 通道(不产生 analysis 推理),走 completions 接口。
        对应 Qwen3 的 enable_thinking=False(方法规定该类链不推理)。"""
        with LLMClient._OSS_LOCK:                 # 多线程下 transformers 懒加载并发导入会失败,加锁只加载一次
            if LLMClient._OSS_TOK is None:
                from transformers import AutoTokenizer
                LLMClient._OSS_TOK = AutoTokenizer.from_pretrained(os.environ.get('OSS_TOKENIZER', '/data/fxy/models/gpt-oss-20b'))
        prompt = LLMClient._OSS_TOK.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, reasoning_effort='low') + '<|channel|>final<|message|>'
        last = None
        for attempt in range(self.retries):
            try:
                r = self._client.completions.create(model=self.model, prompt=prompt, max_tokens=max_tokens, temperature=temperature, top_p=top_p,
                                                    stop=['<|return|>', '<|end|>', '<|start|>'])
                return (r.choices[0].text or '').strip()
            except Exception as e:
                last = e
                time.sleep(self.backoff * (attempt + 1))
        raise RuntimeError(f'LLM call failed after {self.retries} retries: {last}')

    _QW_TOK = None
    prefill = None        # e340:(首轮文本, 追问文本);None 或空串 = 该类轮次走普通 chat

    def _prefill_text(self):
        """e340:按当前轮次取 think 预填文本(runner 把轮次记在 transition._TLS.cur_key = 'did|j')。"""
        if not self.prefill: return ''
        from mtsql.planning.transition import _TLS
        try: j = int(str(getattr(_TLS, 'cur_key', 'x|0')).rsplit('|', 1)[-1])
        except ValueError: j = 0
        return self.prefill[1 if j > 0 else 0] or ''

    def _chat_prefill(self, messages, text, max_tokens, temperature, top_p):
        """e340:预填 think 开头,走 completions 接口(模板按 enable_thinking=True 渲染后接 <think>)。返回形式与 chat 的 content 相同(含 think 块)。"""
        with LLMClient._OSS_LOCK:
            if LLMClient._QW_TOK is None:
                from transformers import AutoTokenizer
                LLMClient._QW_TOK = AutoTokenizer.from_pretrained(os.environ.get('QW_TOKENIZER', '/data/fxy/models/qwen3-8b'))
        head = '<think>\n' + text
        prompt = LLMClient._QW_TOK.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=True) + head
        last = None
        # A prefill experiment must fail visibly when the server is saturated.
        # The SDK's own retries otherwise multiply each 300 s timeout by three,
        # and eight outer retries can silently turn one turn into a two-hour blank.
        attempts = min(self.retries, 2)
        for attempt in range(attempts):
            try:
                r = self._client.with_options(max_retries=0).completions.create(model=self.model, prompt=prompt, max_tokens=max_tokens, temperature=temperature, top_p=top_p)
                continuation = r.choices[0].text or ''
                if '</think>' in continuation and re.search(r'\b(?:SELECT|WITH)\b', continuation.split('</think>', 1)[1], re.I):
                    return head + continuation
                # A truncated/repetitive thought contains no final answer. Use a
                # direct non-thinking answer for this turn and record the fallback
                # in the trace, rather than silently scoring an empty SQL.
                fallback = self._client.with_options(max_retries=0).chat.completions.create(
                    model=self.model, messages=messages, max_tokens=max_tokens,
                    temperature=temperature, top_p=top_p,
                    extra_body={'chat_template_kwargs': {'enable_thinking': False}},
                )
                answer = fallback.choices[0].message.content or ''
                # Non-SQL user turns exist in CoSQL. Preserve an abstention as a
                # model output to be scored, rather than treating it as an API failure.
                if not answer.strip():
                    raise RuntimeError('prefill fallback returned an empty answer')
                return 'PREFILL_FALLBACK\n' + answer
            except Exception as e:
                last = e
                if attempt + 1 < attempts:
                    time.sleep(self.backoff * (attempt + 1))
        raise RuntimeError(f'LLM prefill call failed after {attempts} attempts: {last}')

    def chat(self, messages, max_tokens=2000, temperature=0.0, top_p=1, think=None):
        # think=None -> use client default; pass think=False for fast no-CoT calls (e042 schema pruner)
        use_think = self.think if think is None else think
        if use_think and self.prefill:
            _pf = self._prefill_text()
            if _pf: return self._chat_prefill(messages, _pf, max_tokens, temperature, top_p)
        kwargs = dict(model=self.model, messages=messages, max_tokens=max_tokens,
                      temperature=temperature, top_p=top_p)
        # 'qwen' anywhere in the id, not just as a prefix: a local vllm server reports the model as
        # its filesystem path (e.g. /data/vllm/models/Qwen3.8-27B-AWQ), and a prefix test would
        # SILENTLY drop the flag — making think/no-think routes identical without any error.
        if 'qwen' in str(self.model).lower():
            kwargs['extra_body'] = {'chat_template_kwargs': {'enable_thinking': bool(use_think)}}
        if 'gpt-oss' in str(self.model).lower():
            if not use_think and os.environ.get('OSS_NOTHINK', 'final') == 'final':
                return self._oss_final(messages, max_tokens, temperature, top_p)   # e257:非思考 = 跳过 analysis 通道直接写 final
            # e256:思考链 = medium(harmony 默认);OSS_NOTHINK=low 时非思考链 = low(oss / oss2 的旧映射)。推理 token 计入上限,另加 4000
            kwargs['extra_body'] = {'reasoning_effort': 'medium' if use_think else 'low'}
            kwargs['max_tokens'] = max_tokens + 4000
        last = None
        for attempt in range(self.retries):
            try:
                r = self._client.chat.completions.create(**kwargs)
                return r.choices[0].message.content or ''
            except Exception as e:            # rate limits / transient network — retry
                last = e
                time.sleep(self.backoff * (attempt + 1))
        raise RuntimeError(f'LLM call failed after {self.retries} retries: {last}')
