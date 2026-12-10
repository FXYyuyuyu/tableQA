"""Run authorized 4B/14B rollouts after 8B and restore the original named services."""
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
os.chdir(ROOT)
PY = "/data/fxy/envs/CoE-SQL/bin/python"
VLLM = "/data/vllm/venv/bin/vllm"
ORIGINAL = {8017:"e376_gpu0",8018:"e376_gpu1"}
ENV = dict(os.environ,PYTHONPATH="src:.",PYTHONHASHSEED="0",NO_PROXY="127.0.0.1,localhost",no_proxy="127.0.0.1,localhost")
LOCAL_HTTP = build_opener(ProxyHandler({}))


def status(stage, **extra):
    p=OUT/"scale_status.tmp"
    p.write_text(json.dumps(dict(stage=stage,time=time.strftime("%Y-%m-%d %H:%M:%S"),**extra),indent=2))
    p.replace(OUT/"scale_status.json")
    print(stage,extra,flush=True)


def has(name):
    return subprocess.run(["tmux","has-session","-t","="+name],capture_output=True).returncode==0


def served(port):
    try:
        with LOCAL_HTTP.open(f"http://127.0.0.1:{port}/v1/models",timeout=3) as r:
            return json.load(r)["data"][0]["id"]
    except OSError:
        return None


def stop(name,port,model):
    if not has(name):
        return
    pane=int(subprocess.check_output(["tmux","display-message","-p","-t","="+name+":","#{pane_pid}"]))
    children=Path(f"/proc/{pane}/task/{pane}/children").read_text().split()
    for pid in [pane,*map(int,children)]:
        path=Path(f"/proc/{pid}/cmdline")
        if not path.exists():continue
        args=path.read_bytes().decode().strip("\0").split("\0")
        if VLLM in args and "--port" in args and args[args.index("--port")+1]==str(port) and args[args.index("--served-model-name")+1]==model:
            os.kill(pid,signal.SIGTERM)
            break
    else:raise RuntimeError(f"Unrecognized service in {name}")
    for _ in range(120):
        if not has(name):return
        time.sleep(2)
    raise RuntimeError(f"{name} did not exit cleanly")


def start(size,port):
    name=ORIGINAL[port] if size=="8" else f"e396_q{size}_{port}"
    model=f"Qwen3-{size}B"
    if has(name):
        assert served(port)==model
        return
    gpu="0,1" if size=="14" else str(port-8017)
    cmd=["env","VLLM_BATCH_INVARIANT=1","FLASHINFER_DISABLE_VERSION_CHECK=1",
         "CUDA_HOME=/data/vllm/venv/lib/python3.12/site-packages/nvidia/cu13","CUDA_VISIBLE_DEVICES="+gpu,
         VLLM,"serve",f"/data/fxy/models/qwen3-{size}b","--served-model-name",model,"--host","127.0.0.1",
         "--port",str(port),"--gpu-memory-utilization","0.87" if size=="14" else "0.90",
         "--max-model-len","16384","--enable-prefix-caching"]
    if size=="14":cmd+=["--tensor-parallel-size","2"]
    log=OUT/f"service_q{size}_{port}.log"
    subprocess.run(["tmux","new-session","-d","-s",name,"exec "+shlex.join(cmd)+" >> "+shlex.quote(str(log))+" 2>&1"],check=True)
    for _ in range(240):
        if served(port)==model:return
        if not has(name):break
        time.sleep(5)
    raise RuntimeError(f"{model} startup failed at {port}; see {log}")


def ready(ds, folder):
    return len(list((folder/ds).glob("*.json")))==(422 if ds=="sparc" else 293)


def main():
    while not all(ready(ds,OUT) for ds in ["sparc","cosql"]):
        time.sleep(45)
    # All outputs are written atomically after inference; wait for process cleanup too.
    while any(has("e396_"+ds) for ds in ["sparc","cosql"]):time.sleep(5)
    while any(has(name) and served(port)!="Qwen3-8B" for port,name in ORIGINAL.items()):
        time.sleep(10)
    status("switching_after_complete_8b_generation")
    try:
        for port,name in ORIGINAL.items():stop(name,port,"Qwen3-8B")
        for size in ["4","14"]:
            ports=[8017,8018] if size=="4" else [8017]
            if all(ready(ds,OUT/f"q{size}b") for ds in ["sparc","cosql"]):continue
            status("starting_model",size=size)
            for p in ports:start(size,p)
            status("generating",size=size)
            procs=[]
            for ds in ["sparc","cosql"]:
                with (OUT/f"generate_q{size}_{ds}.log").open("a") as log:
                    procs.append(subprocess.Popen([PY,"-u",str(OUT/"resume_independent.py"),size,ds],env=ENV,stdout=log,stderr=subprocess.STDOUT))
            codes=[p.wait() for p in procs]
            if any(codes) or not all(ready(ds,OUT/f"q{size}b") for ds in ["sparc","cosql"]):
                raise RuntimeError(f"{size}B incomplete: {codes}")
            for port in ports:stop(f"e396_q{size}_{port}",port,f"Qwen3-{size}B")
    finally:
        status("restoring_8b")
        for size in ["4","14"]:
            for port in ORIGINAL:stop(f"e396_q{size}_{port}",port,f"Qwen3-{size}B")
        for port in ORIGINAL:start("8",port)
        with (OUT/"restore_calibration.log").open("a") as log:
            subprocess.run([PY,"src/experiments/e225_follow_form/check_engine.py"],env=ENV,stdout=log,stderr=subprocess.STDOUT,check=True)
        status("original_8b_calibrated")
    with (OUT/"scale_eval.log").open("a") as log:
        for script in ["evaluate","summarize"]:
            subprocess.run([PY,"-u",str(OUT/f"{script}.py"),"scale"],env=ENV,stdout=log,stderr=subprocess.STDOUT,check=True)
    status("complete")


if __name__=="__main__":
    try:main()
    except Exception as exc:
        status("failed",error=repr(exc))
        raise
