from huggingface_hub import snapshot_download
for rid, d in (('Qwen/Qwen3-4B', '/data/fxy/models/qwen3-4b'), ('Qwen/Qwen3-14B', '/data/fxy/models/qwen3-14b')):
    print('下载', rid, flush=True)
    snapshot_download(repo_id=rid, local_dir=d, max_workers=8,
                      allow_patterns=['*.json', '*.safetensors', '*.txt', 'tokenizer*', '*.model', 'merges.txt', 'vocab.json'])
    print('完成', rid, flush=True)
