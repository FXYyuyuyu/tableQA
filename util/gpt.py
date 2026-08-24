import openai
import os
import time

# New-style client for DeepSeek (openai-compatible) and new OpenAI SDK (>=1.0)
_client = None
_client_sig = None


def _get_client(args):
    global _client, _client_sig
    api_key = getattr(args, 'api_key', None) or os.environ.get('DEEPSEEK_API_KEY') or os.environ.get('OPENAI_API_KEY')
    base_url = getattr(args, 'base_url', None)
    sig = (api_key, base_url)
    if _client is None or sig != _client_sig:
        kwargs = {'api_key': api_key}
        if base_url:
            kwargs['base_url'] = base_url
        _client = openai.OpenAI(**kwargs)
        _client_sig = sig
    return _client


def _sanitize_prompt(prompt):
    # [NEW] proactively replace non-ASCII in prompt messages before sending,
    # avoids UnicodeEncodeError on servers without en_US.UTF-8 locale installed
    if isinstance(prompt, list):
        return [
            {k: (v.encode('ascii', 'replace').decode('ascii') if isinstance(v, str) else v)
             for k, v in m.items()}
            for m in prompt
        ]
    return prompt


def get_response(prompt, args, max_tokens):
    # [NEW] sanitize upfront: replace non-ASCII in prompt before sending (no en_US.UTF-8 locale needed)
    prompt = _sanitize_prompt(prompt)
    while 1:
        if isinstance(prompt, str):
            pass
        else:
            try:
                # ---- DeepSeek / new OpenAI SDK (>=1.0) ----
                client = _get_client(args)
                kwargs = dict(model=args.gpt, messages=prompt, max_tokens=max_tokens,
                              temperature=0, top_p=1, frequency_penalty=0, presence_penalty=0)
                if str(args.gpt).startswith('Qwen'):
                    # [H5] local Qwen3 via vllm: disable thinking mode so output matches the CoE
                    # "So SQL N-1" format (and is fast) — the fair non-reasoning comparison to deepseek
                    kwargs['extra_body'] = {'chat_template_kwargs': {'enable_thinking': False}}
                response = client.chat.completions.create(**kwargs)
                return response.choices[0].message.content
                # ---- Original OpenAI SDK (<1.0), keep for reference ----
                # response = openai.ChatCompletion.create(
                #     model=args.gpt,
                #     messages=prompt,
                #     max_tokens=max_tokens,
                #     temperature=0,
                #     top_p=1,
                #     frequency_penalty=0,
                #     presence_penalty=0
                # )
                # return response['choices'][0]['message']['content']
            except Exception as e:
                msg = str(e).lower()
                if any(k in msg for k in ["maximum context length", "context_length_exceeded", "reduce the length"]):
                    return None
                if str(e).startswith("This model's maximum context length is"):
                    return None
                if "ascii" in msg and "codec" in msg:
                    # print actual exception type/repr to diagnose root cause
                    safe_err = repr(e).encode('ascii', 'replace').decode('ascii')
                    print(f'Warning: encoding error [{type(e).__name__}: {safe_err}], skipping turn ...')
                    return None
                print(f'Error: {e}')
                print('Retrying ...')
                time.sleep(10)
