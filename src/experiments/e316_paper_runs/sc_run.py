#!/usr/bin/env python3
"""e316 P1:SC@8 同算力基线。同一链配置采样 8 条独立轨迹(各自历史);Qwen3 思考模式推荐采样 T=0.6 / top_p=0.95 / top_k=20,
第 k 条链固定请求种子 1000+k(vLLM 按请求种子采样 ⇒ 同提示同种子可复现,同步阶段"未偏离则复用原输出"仍成立)。
--sync:以独立轨迹为原始运行,做与冻结配置同一实现的同步共识(e237 run_dialog,τ=5,只换上一轮 SQL 行)。
不改核心代码:采样只在本脚本的 SampledClient 里(覆盖 LLMClient.chat)。
用法:sc_run.py <基座运行名> <标签> [--sync] [--split dev] [--ports 8017,8018] [--workers 12]
  独立 → src/runs/<标签>_s{k}/;同步 → src/runs/<标签>y_s{k}/"""
import argparse, json, os, sys, threading, time, traceback
from concurrent.futures import ThreadPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO)
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e184_sync_gate'), os.path.join(REPO, 'src/experiments/e237_sync_consensus')]
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
from mtsql.llm.client import LLMClient
from mtsql.data.loader import load_dialogues
from mtsql.pipeline.trace import TraceWriter
import sync_run as SR
import sync_consensus as SC
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20)


class SampledClient(LLMClient):
    """全部调用改为带种子的采样(top_k 走 vLLM extra_body);思考开关同 LLMClient.chat(Qwen3)。"""
    def __init__(self, *a, seed=0, temperature=0.6, top_p=0.95, top_k=20, **kw):
        super().__init__(*a, **kw); self.seed, self.t, self.p, self.k = seed, temperature, top_p, top_k

    def chat(self, messages, max_tokens=2000, temperature=0.0, top_p=1, think=None):
        use_think = self.think if think is None else think
        kwargs = dict(model=self.model, messages=messages, max_tokens=max_tokens, temperature=self.t, top_p=self.p, seed=self.seed,
                      extra_body={'top_k': self.k, 'chat_template_kwargs': {'enable_thinking': bool(use_think)}})
        last = None
        for attempt in range(self.retries):
            try:
                r = self._client.chat.completions.create(**kwargs)
                return r.choices[0].message.content or ''
            except Exception as e:
                last = e
                time.sleep(self.backoff * (attempt + 1))
        raise RuntimeError(f'LLM call failed after {self.retries} retries: {last}')


def build(base, tag, ports, sync):
    pr = make_prompter(RunConfig.from_yaml(f'src/runs/{base}/config.yaml'))     # 8 条链配置相同,共用一个提示构造器
    chains = []
    for k in range(8):
        cfg = RunConfig.from_yaml(f'src/runs/{base}/config.yaml')
        src = f'{tag}_s{k}'; cfg.run_name = f'{tag}y_s{k}' if sync else src
        cfg.base_url = f'http://localhost:{ports[k % len(ports)]}/v1'
        llm = SampledClient(cfg.model, cfg.base_url, cfg.api_key, think=getattr(cfg, 'think', False), seed=1000 + k, **SAMPLING)
        chains.append(dict(run=src, cfg=cfg, prompter=pr, llm=llm, orig=SR.load_orig(src) if sync else {}))
    return chains


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('base'); ap.add_argument('tag'); ap.add_argument('--sync', action='store_true')
    ap.add_argument('--split', default='dev'); ap.add_argument('--ports', default='8017,8018'); ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--max', type=int, default=0)        # 冒烟测试:只跑前 N 段
    A = ap.parse_args()
    chains = build(A.base, A.tag, A.ports.split(','), A.sync)
    dlgs = load_dialogues(chains[0]['cfg'].dataset, A.split)
    if getattr(chains[0]['cfg'], 'dialog_ids', ''):
        ids = json.load(open(chains[0]['cfg'].dialog_ids)); dlgs = [dlgs[i] for i in ids]
    if A.max: dlgs = dlgs[:A.max]
    n_turns = sum(len(d['interaction']) for d in dlgs)
    if A.sync:
        for ch in chains:
            if len(ch['orig']) != n_turns: print(f'{ch["run"]} 原始轨迹不完整 {len(ch["orig"])}/{n_turns},停止', flush=True); sys.exit(1)
    writers = []
    for k, ch in enumerate(chains):
        ch['cfg'].snapshot()
        json.dump(dict(SAMPLING, seed=1000 + k, base=A.base, sync=A.sync, min_votes=5 if A.sync else None),
                  open(os.path.join(ch['cfg'].run_dir, 'sampling.json'), 'w', encoding='utf-8'), ensure_ascii=False)
        writers.append(TraceWriter(ch['cfg'].run_dir))
    SC.OPT.update(min_votes=5, style='sql')
    inner = ThreadPoolExecutor(max_workers=8 * A.workers)
    lk = threading.Lock(); cnt = [0]; t0 = time.time()

    def one(i):
        try:
            out = SC.run_dialog(chains, i, dlgs[i], inner, 'replace' if A.sync else 'none', force=not A.sync)
        except Exception:
            print(f'  段 {i} 失败:{traceback.format_exc()[-400:]}', flush=True); return
        with lk:
            for c, w in enumerate(writers):
                for t in out[c]: w.write_turn(t)
                w.finish_dialog(str(i), out[c])
            cnt[0] += 1
            if cnt[0] % 20 == 0: print(f'  {cnt[0]} 段 {time.time() - t0:.0f}s', flush=True)

    for p in range(3):                                    # 失败段(请求超时等)最多补跑两遍
        todo = [i for i in range(len(dlgs)) if not all(w.is_done(str(i)) for w in writers)]
        print(f'{A.tag} {"同步" if A.sync else "独立"} 第 {p + 1} 遍:待跑 {len(todo)} / {len(dlgs)} 段', flush=True)
        if not todo: break
        with ThreadPoolExecutor(max_workers=A.workers) as ex: list(ex.map(one, todo))
    left = [i for i in range(len(dlgs)) if not all(w.is_done(str(i)) for w in writers)]
    print('完成' if not left else f'仍有 {len(left)} 段未完成', flush=True)
    sys.exit(0 if not left else 1)


if __name__ == '__main__':
    main()
