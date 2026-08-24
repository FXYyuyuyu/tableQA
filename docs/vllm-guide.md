# vLLM 使用教程（通用参考）

vLLM 是高吞吐 LLM 推理引擎，核心卖点是 PagedAttention + Continuous Batching，
适合本地部署开源模型并提供 OpenAI 兼容 API。本文覆盖最常用的使用方式。

---

## 0. 安装

```bash
conda create -n vllm python=3.10 -y
conda activate vllm
pip install vllm            # 会带上匹配的 torch；对 CUDA 版本敏感，尽量独立环境
```

验证：`python -c "import vllm; print(vllm.__version__)"`

---

## 1. 两种使用方式

### 方式 A：起一个 OpenAI 兼容 HTTP 服务（最常用）

适合：多项目共用、前后端解耦、长期驻留。

```bash
python -m vllm.entrypoints.openai.api_server \
  --model <模型名或本地路径> \
  --served-model-name my-model \      # 对外暴露的模型名，客户端 model= 要对上
  --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size 2 \          # = 用几张卡
  --gpu-memory-utilization 0.90 \
  --max-model-len 32768 \
  --dtype bfloat16 \
  --api-key sk-local-xxx              # 可选鉴权
```

> 新版也可用 `vllm serve <model> --port 8000 ...` 这个等价简写。

客户端（任意项目，只需 `pip install openai`）：

```python
from openai import OpenAI
client = OpenAI(base_url="http://<ip>:8000/v1", api_key="sk-local-xxx")

resp = client.chat.completions.create(
    model="my-model",
    messages=[{"role": "user", "content": "你好"}],
    temperature=0.7, max_tokens=512,
)
print(resp.choices[0].message.content)
```

### 方式 B：Python 库内嵌离线批量推理

适合：一次性跑大批数据，不需要常驻服务，吞吐最高。

```python
from vllm import LLM, SamplingParams

llm = LLM(model="meta-llama/Llama-3.1-8B-Instruct",
          tensor_parallel_size=2, max_model_len=8192)

sp = SamplingParams(temperature=0.7, max_tokens=512)

# 推荐用 chat 接口，自动套对话模板
outputs = llm.chat(
    [[{"role": "user", "content": "讲个笑话"}],
     [{"role": "user", "content": "1+1=?"}]],
    sp,
)
for o in outputs:
    print(o.outputs[0].text)

# 或纯文本补全
outputs = llm.generate(["The capital of France is"], sp)
```

离线批量是 vLLM 吞吐最高的用法：一次 `generate` 传成千上万条 prompt，引擎自动做 continuous batching。

---

## 2. 关键启动参数速查

| 参数 | 作用 | 调优建议 |
|------|------|----------|
| `--model` | HF 名或本地权重目录 | 本地路径避免重复下载 |
| `--served-model-name` | 对外模型名 | 让它等于客户端 `model=` |
| `--tensor-parallel-size` (TP) | 单机多卡张量并行 | = GPU 数；模型放不下单卡时用 |
| `--pipeline-parallel-size` (PP) | 流水线并行 | 跨多机时配合 TP 用 |
| `--gpu-memory-utilization` | 显存占用上限(0~1) | 默认 0.9；OOM 调低；同机共用调低 |
| `--max-model-len` | 上下文长度上限 | 受 KV cache 显存限制，按需给 |
| `--dtype` | 计算精度 | `bfloat16`/`float16`/`auto` |
| `--quantization` | 量化 | `awq` `gptq` `fp8`，省显存 |
| `--max-num-seqs` | 最大并发序列数 | 高并发可调大 |
| `--enable-prefix-caching` | 前缀 KV 缓存复用 | 多 prompt 共享长前缀时显著提速 |
| `--trust-remote-code` | 允许执行模型自定义代码 | 部分模型（如 DeepSeek/Qwen）需要 |
| `--enforce-eager` | 关闭 CUDA Graph | 调试用；正常别开，会变慢 |

---

## 3. 显存怎么估算（够不够跑）

显存 ≈ 权重 + KV cache + 激活。粗算：
- 权重：`参数量 × 每参数字节数`。bf16 = 2 字节 → 7B≈14GB，70B≈140GB。
- KV cache：随 `max_model_len × 并发数` 线性增长，由 `gpu_memory_utilization` 划走的剩余显存承载。

放不下时的手段（按优先级）：
1. 加卡 → 调大 `--tensor-parallel-size`
2. 量化 → `--quantization awq`（需要量化版权重）或 `fp8`
3. 降 `--max-model-len`
4. 降 `--gpu-memory-utilization`（同机共用时）

---

## 4. 常用调用细节

### 多卡 / 多机
- 单机多卡：只设 `--tensor-parallel-size N`。
- 多机：用 Ray 起集群，再配 TP×PP；或直接用官方多节点脚本。

### 采样参数（OpenAI 接口里都支持）
`temperature` `top_p` `max_tokens` `stop` `n`（采样条数）`seed`（可复现）。
vLLM 扩展参数通过 `extra_body` 传，例如 `{"top_k": 20, "repetition_penalty": 1.05}`。

### 流式输出
```python
stream = client.chat.completions.create(model="my-model",
    messages=[...], stream=True)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="")
```

### 结构化 / JSON 输出
vLLM 支持 guided decoding，通过 `extra_body` 传：
```python
extra_body={"guided_json": <json_schema>}        # 强制符合 schema
extra_body={"guided_regex": r"\d{4}-\d{2}-\d{2}"} # 强制匹配正则
extra_body={"guided_choice": ["yes", "no"]}      # 限定取值
```

---

## 5. 运维要点

- **后台常驻**：`nohup ... > vllm.log 2>&1 &`，或用 systemd / tmux / screen。
- **健康检查**：`curl http://<ip>:8000/v1/models` 列出已加载模型；`/health` 返回存活。
- **监控指标**：`/metrics` 暴露 Prometheus 指标（吞吐、KV 利用率、排队时延）。
- **远程访问**：`--host 0.0.0.0` + 放行端口；跨网用 `ssh -L 8000:localhost:8000 user@host` 端口转发。
- **多模型**：一个进程通常只服务一个模型；多模型起多个端口，或用 router（如 LiteLLM）聚合。
- **环境隔离**：vLLM 与业务代码分环境/分机器，只通过 HTTP 对接，互不影响依赖。

---

## 6. 常见报错排查

| 现象 | 原因 / 解决 |
|------|-------------|
| CUDA out of memory | 调低 `--gpu-memory-utilization` / 降 `--max-model-len` / 量化 / 加卡 TP |
| 模型加载报 trust remote code | 加 `--trust-remote-code` |
| 别的机器连不上 | `--host` 没设 `0.0.0.0`，或防火墙没放行端口 |
| 客户端 model not found | `model=` 与 `--served-model-name` 不一致 |
| 上下文超长报错 | 请求 token 数超过 `--max-model-len`，调大或截断输入 |
| 启动极慢/卡住 | 首次下载权重；或编译 CUDA graph，正常等待即可 |
| 版本/CUDA 不匹配 | vLLM 与 torch/cuda 强绑定，重建干净环境按官方版本装 |

---

## 7. 最小可跑示例（服务端 + 客户端）

```bash
# 终端1：起服务
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --served-model-name qwen --host 0.0.0.0 --port 8000

# 终端2：测试
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen","messages":[{"role":"user","content":"hi"}]}'
```

对接本项目：`python main.py --base_url http://localhost:8000/v1 --api_key EMPTY --gpt qwen ...`
