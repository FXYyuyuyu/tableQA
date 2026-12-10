"""Resume uncompleted dialogues; preserve the original generator and decode inputs."""
from pathlib import Path
import mtsql.llm.client as client
from stream_transport import StreamingClient
client.LLMClient=StreamingClient
source=Path(__file__).with_name('generate.py')
exec(compile(source.read_text(),str(source),'exec'),globals())
