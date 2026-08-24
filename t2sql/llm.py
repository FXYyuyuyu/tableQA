"""LLM client with multi-candidate SAMPLING (the thing util/gpt.py can't do -- temp hardcoded 0).
Used to generate K diverse candidates per turn. Multi-provider via base_url.
"""
import os
import time
import openai
from concurrent.futures import ThreadPoolExecutor

_clients = {}


def _client(api_key, base_url):
    k = (api_key, base_url)
    if k not in _clients:
        kw = {'api_key': api_key}
        if base_url:
            kw['base_url'] = base_url
        _clients[k] = openai.OpenAI(**kw)
    return _clients[k]


def _one(client, messages, model, temperature, top_p, max_tokens, retries=5):
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=model, messages=messages, temperature=temperature,
                top_p=top_p, max_tokens=max_tokens)
            return r.choices[0].message.content
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(5)


def sample(messages, model, api_key, base_url=None, n=5, temperature=0.7,
           top_p=0.95, max_tokens=2000, max_workers=8):
    """Return n sampled completions. Tries the batched `n` param once; if the provider rejects it
    (DeepSeek/Qwen support only n=1), fall back to n single calls — run CONCURRENTLY (independent
    requests, IO-bound) so K samples don't serialize."""
    client = _client(api_key, base_url)
    try:
        resp = client.chat.completions.create(
            model=model, messages=messages, n=n, temperature=temperature,
            top_p=top_p, max_tokens=max_tokens)
        outs = [c.message.content for c in resp.choices]
        if len(outs) >= n:
            return outs[:n]
    except Exception:
        pass                                  # provider lacks n>1 -> concurrent single calls below
    with ThreadPoolExecutor(max_workers=min(n, max_workers)) as pool:
        futs = [pool.submit(_one, client, messages, model, temperature, top_p, max_tokens)
                for _ in range(n)]
        return [f.result() for f in futs]
