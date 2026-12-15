"""Same e548b demonstrations and native P7. Rebuild only the shared representation."""

import sys
from threading import local
from context import H, E, OLD, build, g, inputs, lines, message
from retrieve import demos
from generate547 import ask, OpenAI, ThreadPoolExecutor

tls = local()
original = g.native.SingleCall.chat


def intervene(self, messages, max_tokens=4000, **kwargs):
    old, new, qs, history = tls.edit
    prompt = messages[-1]["content"]
    prefix, marker, _ = prompt.rpartition("User dialogue before this turn:\n")
    assert marker and prefix.count(demos(old)) == 1
    text = prefix.replace(demos(old), demos(new))
    if len(qs) > 2:
        text += "Earlier user questions:\n" + "\n".join(qs[:-2]) + "\n"
    text += f"Previous question: {qs[-2]}\nPrevious public decision:\n{lines(history)}\n\nCurrent question: {qs[-1]}"
    return original(
        self, messages[:-1] + [dict(messages[-1], content=text)], max_tokens, **kwargs
    )


g.native.SingleCall.chat = intervene
ds = sys.argv[1]
n = int(sys.argv[2])
baseline, plans = inputs(ds)
prior = g.read((H / f"eval{n - 1}" if n > 1 else OLD / "eval3") / f"public_{ds}.json")
cache_file = H / f"calls{max(1, n - 1)}_{ds}.json"
cache = g.read(cache_file) if cache_file.exists() else {}
questions = {}
for r in g.read(E / "e273_select_train" / f"cache_dev_e335ng_{ds[0]}.json"):
    questions.setdefault(r["did"], []).append(r["q"])
g.native.HERE = H
(H / "requests" / ds).mkdir(parents=True, exist_ok=True)
tok, cfg, prompt = g.setup(ds, "dev")
clients = [
    OpenAI(
        base_url=f"http://127.0.0.1:{port}/v1",
        api_key="EMPTY",
        timeout=600,
        max_retries=1,
    )
    for port in (8017, 8018)
]


def work(k):
    did, t = k.split(".")
    t = int(t)
    previous = prior[f"{did}.{t - 1}"]["witness"]
    old = baseline[k]["witness"]
    qs = questions[did][: t + 1]
    state = build(ds, k, plans, old, previous)
    if k in cache:
        item = cache[k]["witness"]
        if (
            item["previous"] == previous
            and item["state"] == state
            and item["selected"] == old["selected"]
        ):
            return k, cache[k]
    tls.edit = (old["original"], old["selected"], qs, state["history"])
    item = ask(did, t, plans[did]["db"], qs, message(state), clients, tok, cfg, prompt)
    item.update(previous=previous, selected=old["selected"], state=state)
    print("completed", k)
    return k, {"witness": item}


with ThreadPoolExecutor(20) as pool:
    out = dict(pool.map(work, baseline))
g.write(H / f"calls{n}_{ds}.json", out)
