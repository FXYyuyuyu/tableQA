"""Download the two published full-precision snapshots and verify each SHA-256."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import shutil
from urllib.parse import quote
from urllib.request import ProxyHandler, Request, build_opener, urlopen
import time

MODELS = {
    'oss': ('openai-mirror/gpt-oss-20b', 'gpt-oss-20b'),
    'r1': ('deepseek-ai/DeepSeek-R1-Distill-Llama-8B', 'DeepSeek-R1-Distill-Llama-8B'),
    'deepseek7': ('deepseek-ai/deepseek-coder-7b-instruct-v1.5', 'deepseek-coder-7b-instruct-v1.5'),
    'deepseek': ('deepseek-ai/deepseek-coder-6.7b-instruct', 'deepseek-coder-6.7b-instruct'),
    'llama_sc7': ('LLM-Research/Meta-Llama-3.1-8B-Instruct', 'Meta-Llama-3.1-8B-Instruct'),
    'llama': ('LLM-Research/Meta-Llama-3.1-8B-Instruct', 'Meta-Llama-3.1-8B-Instruct'),
}
REPO = 'https://modelscope.cn'
MODEL_ROOT = Path('/data/fxy/models')


def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as contents:
        for block in iter(lambda: contents.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def download(key):
    repo, name = MODELS[key]
    dest = MODEL_ROOT / name
    dest.mkdir(exist_ok=True)
    manifest = dest / 'e474_snapshot.json'
    if manifest.exists():
        assert all((dest/item['Path']).stat().st_size==item['Size'] for item in json.loads(manifest.read_text())['files'])
        return
    if key == 'deepseek7':
        files = [p for p in sorted(dest.iterdir()) if p.suffix in ('.safetensors','.json')]
        assert sum(p.stat().st_size for p in files if p.suffix=='.safetensors')>=12_000_000_000
        tmp = manifest.with_suffix('.tmp')
        tmp.write_text(json.dumps({'repository':repo,'source':'local', 'files':[
            {'Path':p.name,'Size':p.stat().st_size,'Sha256':file_sha(p)} for p in files]},indent=2)+'\n')
        tmp.replace(manifest)
        return
    with urlopen(f'{REPO}/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true', timeout=30) as response:
        data = json.load(response)['Data']
    settings = {'config.json','generation_config.json','model.safetensors.index.json','tokenizer.json',
                'tokenizer_config.json','special_tokens_map.json','LICENSE','USE_POLICY.md','chat_template.jinja'}
    files = [item for item in data['Files'] if item['Path'] in settings or '/' not in item['Path'] and item['Path'].endswith('.safetensors')]
    assert sum(f['Size'] for f in files) >= 12_000_000_000

    def fetch(item):
        filename = item['Path']
        target = dest / filename
        if target.exists() and target.stat().st_size==item['Size'] and file_sha(target)==item['Sha256']:
            return
        partial = target.with_suffix(target.suffix + '.part')
        url = f'{REPO}/models/{repo}/resolve/master/{quote(filename)}'
        curl = ['curl','--noproxy','*','--fail','--location','--silent','--show-error','--retry','6',
                '--connect-timeout','25','--speed-limit','131072','--speed-time','60']
        if item['Size'] < 64 << 20:
            subprocess.run([*curl,'--continue-at','-','--output',str(partial),url],check=True)
        else:
            chunk_size = 256 << 20
            segments = [(offset,min(offset+chunk_size,item['Size'])-1)
                        for offset in range(0,item['Size'],chunk_size)]

            def download_range(bounds):
                lo, hi = bounds
                piece = target.with_suffix(target.suffix+f'.{lo}.part')
                if piece.exists() and piece.stat().st_size == hi-lo+1:
                    return piece
                limit = hi-lo+1
                for attempt in range(30):
                    have = piece.stat().st_size if piece.exists() else 0
                    if have==limit:
                        break
                    assert have<limit
                    request = Request(url, headers={'Range':f'bytes={lo+have}-{hi}'})
                    try:
                        opener=build_opener(ProxyHandler({}))
                        with opener.open(request,timeout=90) as response, piece.open('ab') as output:
                            actual=response.headers.get('Content-Range','')
                            assert response.status==206 and actual==f'bytes {lo+have}-{hi}/{item["Size"]}', actual
                            for block in iter(lambda:response.read(1<<20),b''):
                                output.write(block)
                    except (OSError, EOFError) as exc:
                        print(key,filename,lo,'retry',attempt,type(exc).__name__,flush=True)
                        time.sleep(min(10,attempt+1))
                assert piece.stat().st_size==limit, (filename,lo)
                print(key,filename,lo,hi,flush=True)
                return piece

            with ThreadPoolExecutor(4) as ranges:
                pieces=list(ranges.map(download_range,segments))
            with partial.open('wb') as output:
                for piece in pieces:
                    with piece.open('rb') as source:
                        shutil.copyfileobj(source,output,length=8<<20)
            for piece in pieces:
                piece.unlink()
        assert partial.stat().st_size == item['Size'] and file_sha(partial) == item['Sha256'], filename
        partial.replace(target)
        print(key, filename, item['Size'], flush=True)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, files))
    packet = {'repository':repo,'source':REPO,'branch':'master','commit':data.get('LatestCommitter'),
              'files':[{k:item[k] for k in ('Path','Size','Sha256')} for item in files]}
    tmp = manifest.with_suffix('.tmp')
    tmp.write_text(json.dumps(packet,indent=2)+'\n')
    tmp.replace(manifest)


if __name__ == '__main__':
    import sys
    download(sys.argv[1])
