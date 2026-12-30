"""OCRBench rows 0-999 for one MLX model on production's build and on the fold, giving way to production.

jpeg-0426.sh holds the GPU for as long as a model takes. On 2026-12-30 its MLX arm loaded while production was loading a
model: production's load hung for three minutes and its client gave up. This runner starts only when production has been
idle for IDLE_MIN minutes with nothing loaded and the card has room, follows production's log while it runs, and removes
its own container at the first sign of a request. It goes on from its last 50-row checkpoint once production is idle again.
The arms take turns of BLOCK rows, so an unfinished run still holds paired rows.

usage: set -a; . gate-host.env; set +a; S=<fold task dir> PROD=<container> WANTF=<fold stamp> jpeg-yield-0426.py [model]
"""
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request

E = os.environ
S, PROD, PORT = E["S"], E["PROD"], E["GATE_PROD_PORT"]
MODEL = sys.argv[1] if len(sys.argv) > 1 else "gemma4:31b-nvfp4"
SLUG = re.sub(r"[.:]", "-", MODEL)
ROWS, BLOCK = int(E.get("LIMIT", "1000")), int(E.get("BLOCK", "250"))
IDLE_MIN, MAX_H = float(E.get("IDLE_MIN", "15")), float(E.get("MAX_H", "20"))
CAP = int(E.get("MLX_LIMIT", str(37 << 30)))  # the model is refused below 34.6 GiB and peaks at 35.7 GiB on these rows
NEED = CAP // (1 << 20) + 12288  # CUDA takes 3 GiB on top of the cap; leave 9 GiB to the card's other users
V = E.get("V", E["GATE_RUNS"] + "/jpeg-0426")
NAME = "jpeg0426-yield"
ARMS = {
    "p": ("maxusai/ollama:v0.40.25-dynres", "0.40.25-dynres-0-geaed741", 11551),
    "f": (E.get("IMGF", "maxusai/ollama:sync-0.40.26-fold"), E["WANTF"], 11552),
}
REQUEST = re.compile(r'source=sched\.go|"/api/(generate|chat|embed|embeddings)"|"/v1/(chat|completions|embeddings|messages|responses)')


def say(text):
    print(f"### {text} {time.strftime('%F %T')}", flush=True)


def sh(*cmd):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout


def get(port, path, body=None, timeout=5):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode() if body else None)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def gpu_free():
    return int(sh("nvidia-smi", "-i", E["GATE_GPU"], "--query-gpu=memory.free", "--format=csv,noheader,nounits"))


def idle():
    """Why production is not idle, or None."""
    if any(REQUEST.search(x) for x in sh("docker", "logs", "--since", f"{int(IDLE_MIN * 60)}s", PROD).splitlines()):
        return f"production had a request in the last {IDLE_MIN:g} min"
    if get(PORT, "/api/ps").get("models"):
        return "production holds a model"
    free = gpu_free()
    return None if free >= NEED else f"{free} MiB free of {NEED} needed"


def down():
    if sh("docker", "ps", "-aq", "--filter", f"name=^{NAME}$").strip():
        with open(f"{V}/log/{NAME}.log", "a") as f:
            f.write(sh("docker", "logs", NAME))
        sh("docker", "rm", "-f", NAME)


class Guard:
    """Follows production's log; at the first request it kills our container and sets .hit."""

    def __init__(self):
        self.hit = threading.Event()
        self.p = subprocess.Popen(["docker", "logs", "-f", "--since", "1s", PROD], stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, errors="replace")
        threading.Thread(target=self.follow, daemon=True).start()

    def follow(self):
        for line in self.p.stdout:
            if REQUEST.search(line):
                self.hit.set()
                sh("docker", "kill", NAME)
                say("yielded: production got a request")
                return

    def stop(self):
        self.p.kill()


def up(arm, guard):
    image, want, port = ARMS[arm]
    out = sh("docker", "run", "-d", "--name", NAME, "--gpus", f'"device={E["GATE_GPU"]}"', "--cpuset-cpus", E["GATE_CPUS"],
             "-v", f"{E['GATE_STORE_VOLUME']}:/root/.ollama", "-v", f"{S}/jitcache:/jitcache", "-e", "CUDA_CACHE_PATH=/jitcache/nv",
             "-e", "MLX_PTX_CACHE_DIR=/jitcache/mlx-ptx-sm120-30cf178b", "-e", f"OLLAMA_MLX_MEMORY_LIMIT={CAP}",
             "-e", "OLLAMA_MLX_DRAFT_UNDER_GRAMMAR=0", "-e", "OLLAMA_KV_CACHE_TYPE=f16", "-e", "OLLAMA_FORMAT_TWO_PASS=1",
             "-e", "OLLAMA_KV_CACHE_DISK_SIZE=0", "-e", "OLLAMA_NOPRUNE=true", "-e", "OLLAMA_MAX_LOADED_MODELS=1",
             "-e", "OLLAMA_NUM_PARALLEL=1", "-e", "OLLAMA_HOST=0.0.0.0:11434", "-p", f"127.0.0.1:{port}:11434", image)
    for _ in range(90):
        if guard.hit.is_set():
            return
        try:
            got = get(port, "/api/version")["version"]
            break
        except Exception:
            time.sleep(1)
    else:
        sys.exit(f"### {image} does not start: {out[-300:]}")
    if got != want:
        sys.exit(f"### {image} serves {got}, not {want}")
    try:
        get(port, "/api/generate", {"model": MODEL, "prompt": "Say yes.", "think": False, "stream": False,
                                    "options": {"num_ctx": 16384, "num_predict": 8, "temperature": 0}}, 1500)
    except Exception as e:
        if not guard.hit.is_set():
            sys.exit(f"### {MODEL} does not answer on {got}: {e} {getattr(e, 'read', lambda: b'')()[:300]}")


def piece(arm, start, n, guard):
    """Rows start..start+n-1; returns the records that were answered before the end or a yield."""
    tag = f"jp0426{arm}y-{SLUG}-r{start}"
    log, final = f"{V}/log/{tag}.log", f"{V}/ext_{tag}_ocrbench.json"
    env = {**E, "LIMIT": str(n), "OFFSET": str(start), "THINK": "false", "NUM_CTX": "16384", "TIMEOUT": E.get("REQ_TIMEOUT", "300")}
    with open(log, "w") as out:
        c = subprocess.Popen([sys.executable, "-u", "extbench.py", f"http://127.0.0.1:{ARMS[arm][2]}", tag, MODEL, "ocrbench"],
                             cwd=V, env=env, stdout=out, stderr=subprocess.STDOUT)
        while c.poll() is None and not guard.hit.is_set():
            bad = [x for x in open(log, errors="replace") if " ERROR " in x]
            if len(bad) >= 3 and not guard.hit.wait(3):
                c.kill()
                sys.exit(f"### {tag} stopped after {len(bad)} failed requests: {bad[0][:200]}")
            time.sleep(1)
        c.terminate()  # it writes its checkpoint on SIGTERM
        try:
            c.wait(20)
        except subprocess.TimeoutExpired:
            c.kill()
            c.wait()
    for path in (final, final.replace(".json", ".partial.json")):
        if os.path.exists(path):
            records = json.load(open(path))["records"]
            os.remove(path)
            good = []
            for r in records:  # an unbroken run of answered rows; the request a yield cut off is asked again
                if r.get("error"):
                    break
                good.append(r)
            if len(good) < len(records) and not guard.hit.is_set():
                sys.exit(f"### {tag}: row {records[len(good)]['i']} failed: {records[len(good)]['error'][:200]}")
            return good
    return []


def main():
    os.makedirs(f"{V}/log", exist_ok=True)
    state = f"{V}/yield-{SLUG}.json"
    done = json.load(open(state)) if os.path.exists(state) else {"p": [], "f": []}
    say(f"JPEG-YIELD start: {MODEL}, rows 0-{ROWS - 1}, held already {len(done['p'])} and {len(done['f'])}")
    end, last, told = time.time() + MAX_H * 3600, None, 0
    while min(len(done["p"]), len(done["f"])) < ROWS:
        arm = min("pf", key=lambda a: (len(done[a]) // BLOCK, a))
        guard = Guard()
        try:
            while why := idle():
                if time.time() > end:
                    say(f"JPEG-YIELD NOT FINISHED within {MAX_H:g} h: {len(done['p'])} and {len(done['f'])} rows; {why}")
                    return 3
                if why.split()[0:4] != last or time.time() - told > 1800:
                    say(f"waiting: {why}")
                    last, told = why.split()[0:4], time.time()
                time.sleep(15)
                if guard.hit.is_set():
                    guard.stop()
                    guard = Guard()
            last = None
            start = len(done[arm])
            n = min(BLOCK - start % BLOCK, ROWS - start)
            say(f"{arm}: rows {start}-{start + n - 1}, {gpu_free()} MiB free")
            up(arm, guard)
            got = [] if guard.hit.is_set() else piece(arm, start, n, guard)
            done[arm] += got
            with open(state + ".new", "w") as f:
                json.dump(done, f)
            os.replace(state + ".new", state)
            say(f"{arm}: kept {len(got)} rows, now {len(done['p'])} and {len(done['f'])} of {ROWS}")
        finally:
            guard.stop()
            down()
    for a in "pf":
        if [r["i"] for r in done[a]] != list(range(ROWS)):
            sys.exit(f"### arm {a} does not hold rows 0-{ROWS - 1} once each")
        with open(f"{V}/ext_jp0426{a}-{SLUG}_ocrbench.json", "w") as f:
            json.dump({"records": done[a]}, f)
    say("JPEG-YIELD DONE")
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(130))
    sys.exit(main())
