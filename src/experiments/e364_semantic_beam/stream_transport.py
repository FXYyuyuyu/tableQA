"""Same Qwen decoding request, incremental HTTP delivery and request diagnostics."""
import hashlib,json,os,threading,time
from pathlib import Path
from mtsql.llm.client import LLMClient

H=Path(os.environ.get('E364_TRANSPORT_LOG',str(Path(__file__).resolve().parent)))
_LOCK=threading.Lock()


def event(value):
    value['at']=time.strftime('%Y-%m-%dT%H:%M:%S%z')
    with _LOCK:
        with (H/'stream_requests.jsonl').open('a') as f:f.write(json.dumps(value,ensure_ascii=False)+'\n')


class StreamingClient(LLMClient):
    def chat(self,messages,max_tokens=2000,temperature=0.0,top_p=1,think=None):
        use_think=self.think if think is None else think
        kwargs=dict(model=self.model,messages=messages,max_tokens=max_tokens,temperature=temperature,top_p=top_p)
        if 'qwen' in str(self.model).lower():kwargs['extra_body']={'chat_template_kwargs':{'enable_thinking':bool(use_think)}}
        request_hash=hashlib.sha256(json.dumps(kwargs,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        from mtsql.planning.transition import _TLS
        identity=dict(key=getattr(_TLS,'cur_key','unknown'),request_sha256=request_hash,think=bool(use_think),max_tokens=max_tokens)
        started=time.monotonic();pieces=[];first=None;last_report=started;chunks=0;finish=None;usage=None
        event(dict(identity,state='started'))
        try:
            with self._client.chat.completions.create(**kwargs,stream=True,stream_options={'include_usage':True}) as stream:
                for item in stream:
                    chunks+=1;now=time.monotonic()
                    if first is None:first=now-started
                    if now-started>1200:raise TimeoutError('stream total1200s deadline')
                    if item.usage is not None:usage=item.usage.model_dump()
                    for choice in item.choices:
                        text=choice.delta.content or ''
                        if text:pieces.append(text)
                        if choice.finish_reason:finish=choice.finish_reason
                    if now-last_report>=15:
                        event(dict(identity,state='receiving',elapsed=round(now-started,2),chunks=chunks,characters=sum(map(len,pieces)),first_chunk_seconds=first));last_report=now
            response=''.join(pieces)
            if not response.strip():raise RuntimeError('empty completed stream')
            event(dict(identity,state='complete',elapsed=round(time.monotonic()-started,2),chunks=chunks,first_chunk_seconds=first,finish_reason=finish,usage=usage,response_sha256=hashlib.sha256(response.encode()).hexdigest()))
            return response
        except Exception as exc:
            event(dict(identity,state='failed',elapsed=round(time.monotonic()-started,2),chunks=chunks,error=repr(exc)))
            raise
