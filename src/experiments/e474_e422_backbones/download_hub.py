"""Use a second source for weight shards with identical published checksums."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import sys
from urllib.request import urlopen

from huggingface_hub import HfApi, hf_hub_download
from download import MODELS, MODEL_ROOT, REPO, file_sha

HUB = {'deepseek':'deepseek-ai/deepseek-coder-6.7b-instruct',
       'llama':'unsloth/Meta-Llama-3.1-8B-Instruct'}


def main(key):
    repo, name = MODELS[key]
    dest = MODEL_ROOT / name
    with urlopen(f'{REPO}/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true', timeout=30) as response:
        metadata = json.load(response)['Data']
    hf = HfApi().model_info(HUB[key],files_metadata=True,timeout=30)
    expected = {x['Path']:x for x in metadata['Files'] if '/' not in x['Path']}
    shards = [x for x in hf.siblings if x.rfilename.endswith('.safetensors')]
    assert set(x.rfilename for x in shards) == {name for name in expected if name.endswith('.safetensors')}
    for s in shards:
        assert expected[s.rfilename]['Sha256']==s.lfs.sha256
    print(key,'alternate pinned',hf.sha,flush=True)

    def fetch(shard):
        path = dest / shard.rfilename
        if path.exists() and file_sha(path)==shard.lfs.sha256:
            return
        local = Path(hf_hub_download(HUB[key],shard.rfilename,revision=hf.sha,local_dir=dest/'.hub_weights',etag_timeout=45))
        assert local.stat().st_size==shard.size and file_sha(local)==shard.lfs.sha256
        os.replace(local,path)
        print(key,shard.rfilename,'verified',flush=True)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(fetch,shards))
    settings={'config.json','generation_config.json','model.safetensors.index.json','tokenizer.json',
              'tokenizer_config.json','special_tokens_map.json','LICENSE','USE_POLICY.md'}
    files=[x for name,x in expected.items() if name in settings or name.endswith('.safetensors')]
    for x in files:
        assert file_sha(dest/x['Path'])==x['Sha256']
    manifest=dict(repository=repo,source=REPO,branch='master',hub_weight_source=HUB[key],hub_revision=hf.sha,
                  files=[{k:x[k] for k in ('Path','Size','Sha256')} for x in files])
    tmp=dest/'e474_snapshot.hub-tmp'
    tmp.write_text(json.dumps(manifest,indent=2)+'\n')
    tmp.replace(dest/'e474_snapshot.json')


if __name__=='__main__':
    main(sys.argv[1])
