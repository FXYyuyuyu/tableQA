import types,unittest
from unittest.mock import Mock,patch
from stream_transport import StreamingClient


class StreamTransportTests(unittest.TestCase):
    def client(self,chunks):
        class Stream:
            def __enter__(self):return iter(chunks)
            def __exit__(self,*_):pass
        c=object.__new__(StreamingClient);c.model='Qwen3-8B';c.think=True
        c._client=types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=Mock(return_value=Stream()))))
        return c

    def chunk(self,text,finish=None):
        return types.SimpleNamespace(usage=None,choices=[types.SimpleNamespace(delta=types.SimpleNamespace(content=text),finish_reason=finish)])

    def test_same_decode_inputs_and_complete_response(self):
        c=self.client([self.chunk('<think>x</think>'),self.chunk('A_SQL: SELECT 1','stop')]);messages=[dict(role='user',content='question')]
        with patch('stream_transport.event') as log:
            answer=c.chat(messages,max_tokens=6000)
        self.assertEqual(answer,'<think>x</think>A_SQL: SELECT 1')
        kwargs=c._client.chat.completions.create.call_args.kwargs
        self.assertEqual({k:v for k,v in kwargs.items() if k not in ['stream','stream_options']},dict(model='Qwen3-8B',messages=messages,max_tokens=6000,temperature=0.0,top_p=1,extra_body={'chat_template_kwargs':{'enable_thinking':True}}))
        self.assertEqual(log.call_args.args[0]['state'],'complete')

    def test_direct_fallback_keeps_no_think_and_empty_is_failure(self):
        c=self.client([self.chunk('',finish='stop')])
        with patch('stream_transport.event'),self.assertRaisesRegex(RuntimeError,'empty completed stream'):c.chat([],think=False)
        self.assertFalse(c._client.chat.completions.create.call_args.kwargs['extra_body']['chat_template_kwargs']['enable_thinking'])


if __name__=='__main__':unittest.main()
