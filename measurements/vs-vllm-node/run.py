"""Whole 8x H100 node: vLLM v0.35.0 + drafter, plain vLLM, our recipe. Four 2-GPU copies behind the same router."""
import json, os, re, shutil, signal, subprocess, sys, time, urllib.request
from pathlib import Path
W = Path(os.environ.get("W", "/w")); sys.path.insert(0, str(W)); import score
MOCK = bool(os.environ.get("MOCK")); NC = int(os.environ.get("NC", "4")); SMOKE = bool(os.environ.get("SMOKE")); P = json.loads((W / "prices.json").read_text())["points"]; OUT = W / "out"; OUT.mkdir(exist_ok=True); Q = W / "q38n/orkit"
MODEL = "Qwen/Qwen3.8-27B-FP8"; REV = "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"
RP = int(os.environ.get("RPORT", "8000")); PORTS = [int(os.environ.get("BPORT", "8100")) + 2 * i for i in range(NC)]; MU = ",".join(f"http://127.0.0.1:{p}/metrics" for p in PORTS)
V = ["vllm", "serve", MODEL, "--revision", REV, "--tensor-parallel-size", "2", "--enable-prompt-tokens-details",
     "--reasoning-parser", "qwen3", "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--host", "127.0.0.1", "--port", "8100"]
DF2 = ["--max-num-seqs", "256", "--mamba-ssm-cache-dtype", "float32", "--speculative-config", json.dumps({"method": "dflash",
       "model": "RedHatAI/Qwen3.8-27B-speculator.dflash2", "revision": "2981a6bd815c90f128ebe1e54eefccd484ded5d2", "num_speculative_tokens": 4})]
o = json.loads((W / "ours.json").read_text())
ARMS = {"vllm-drafter": (V + DF2, {}), "vllm": (V, {}), "recipe": (o["argv"], o["env"] | {"CUDA_HOME": "/opt/specpilot-venv/venv/lib/python3.11/site-packages/nvidia/cu13"})}
# start users/sessions and step: (busy, mix)
START = {"vllm-drafter": ((88, 8), (280, 40)), "vllm": ((16, 4), (120, 20)), "recipe": ((164, 8), (440, 40))}
D_S, D_M, D_C = (24, 15, 24) if MOCK else (240, 300, 600)


def log(*a): print(time.strftime("%H:%M:%SZ", time.gmtime()), *a, flush=True)


def cpus(i):
    """CPUs of copy i: its GPUs' NUMA node, shared evenly by the copies on that node. Same rule for every engine."""
    try:
        bus = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.split()
        node = [int(Path(f"/sys/bus/pci/devices/{b[4:].lower()}/numa_node").read_text()) for b in bus]
        mine = node[2 * i]; same = [j for j in range(NC) if node[2 * j] == mine]; cs = []
        if mine < 0 or node[2 * i + 1] != mine: return None
        for part in Path(f"/sys/devices/system/node/node{mine}/cpulist").read_text().strip().split(","):
            a, _, b = part.partition("-"); cs += range(int(a), int(b or a) + 1)
        cs = [c for c in cs if c in os.sched_getaffinity(0)]; got = cs[same.index(i)::len(same)]
        return ",".join(map(str, got)) if len(got) >= 8 else None
    except Exception as e: log("no pinning:", repr(e)); return None


def up(url):
    try: return urllib.request.urlopen(url, timeout=5).status == 200
    except OSError: return False


def wait(ps, urls, limit):
    t = time.time()
    while not all(up(u) for u in urls):
        if any(p.poll() is not None for p in ps): raise RuntimeError(f"server exited {[p.returncode for p in ps]}")
        if time.time() - t > limit: raise RuntimeError("boot timeout")
        time.sleep(1 if MOCK else 3)


def start(arm, i):
    argv, env = ARMS[arm]; argv = [str(PORTS[i]) if a == "8100" else str(8600 + 20 * i) if a == "8600" else a for a in argv]
    base = {k: v for k, v in os.environ.items() if not k.startswith(("VLLM_", "SGLANG_", "SPECPILOT_"))}
    base |= {"HF_HUB_OFFLINE": "1", "HF_HOME": "/w/hf", "VLLM_HTTP_TIMEOUT_KEEP_ALIVE": "75", "VLLM_NO_USAGE_STATS": "1"} | {k: v.replace("/cache/", f"/cache/c{i}/") if v.startswith("/cache/") else v for k, v in env.items()}
    base["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"; base["CUDA_VISIBLE_DEVICES"] = f"{2 * i},{2 * i + 1}"
    if MOCK: argv = [sys.executable, str(W / "mock.py"), str(PORTS[i])]
    else:
        c = cpus(i)
        if c: argv = ["taskset", "-c", c] + argv
        for v in base.values():
            if v.startswith(f"/cache/c{i}/"): os.makedirs(v, exist_ok=True)
    log(arm, "copy", i, "start", "pinned" if argv[0] == "taskset" else "unpinned")
    return subprocess.Popen(argv, env=base, stdout=open(OUT / f"{arm}.copy{i}.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)


def boot(arm, ps):
    t = time.time(); urls = [f"http://127.0.0.1:{p}/health" for p in PORTS]
    ps.append(start(arm, 0))
    if arm == "recipe":  # the first copy compiles the kernels, the others reuse them
        wait(ps, urls[:1], 3600)
        if not MOCK:
            for i in range(1, NC): shutil.copytree("/cache/c0", f"/cache/c{i}", dirs_exist_ok=True)
    for i in range(1, NC): time.sleep(0 if MOCK else 15); ps.append(start(arm, i))
    wait(ps, urls, 2700)
    ps.append(subprocess.Popen([sys.executable, str(W / "runtime/router.py"), "--replicas", ",".join(f"http://127.0.0.1:{p}" for p in PORTS), "--host", "127.0.0.1", "--port", str(RP),
        "--policy", "least-homes-work", "--balance", "12", "--block-chars", "1024", "--min-match-blocks", "2", "--ready-path", "/health", "--ready-min", "all",
        "--ready-timeout", "10", "--stall-s", "60" if arm == "recipe" else "0", "--home-ttl-s", "600", "--max-open-per-replica", "0"],
        stdout=open(OUT / f"{arm}.router.log", "w"), stderr=subprocess.STDOUT, start_new_session=True))
    wait(ps, [f"http://127.0.0.1:{RP}/ready"], 120); log(arm, "ready after", round(time.time() - t), "s")


def stop(ps):
    for s in (signal.SIGTERM, signal.SIGKILL):
        for p in ps:
            try: os.killpg(p.pid, s)
            except ProcessLookupError: pass
        time.sleep(1 if MOCK else 15)
    for _ in range(0 if MOCK else 40):
        u = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
        if all(int(x) < 2000 for x in u): return
        time.sleep(3)
    if not MOCK: raise RuntimeError("GPU memory still in use")


SEEN = {}
if not MOCK:  # measured on 2026-12-21 (tag node-1221b): 88 users passed the 4 min rung; 96 failed both 10 min runs
    SEEN = {("busy", "vllm-drafter", 88, 0, 240): True, ("busy", "vllm-drafter", 96, 0, 240): False}


def save(s):
    SEEN[s["kind"], s["arm"], s["n"], s["seed"], s["dur"]] = s["pass"]
    with open(OUT / "results.jsonl", "a") as f: f.write(json.dumps(s) + "\n")
    log(s["kind"].upper(), json.dumps(s)); return s


def busy(arm, users, seed, dur):
    if ("busy", arm, users, seed, dur) in SEEN: return SEEN["busy", arm, users, seed, dur]
    d = OUT / f"busy-{arm}-u{users}-s{seed}-d{dur}"; d.mkdir(exist_ok=True); recs = d / f"{d.name}.jsonl"
    rc = subprocess.run([sys.executable, str(W / "t256_load.py"), "--backend", "existing", "--endpoint", f"http://127.0.0.1:{RP}", "--point", "t64x32k",
        "--sessions", str(users), "--gpus", str(2 * NC), "--dur", str(dur), "--ramp", "20", "--drain-grace", "360", "--req-timeout", "480", "--engine", "specpilot" if arm == "recipe" else "vllm",
        "--model", MODEL, "--seed", str(seed), "--max-tokens", "32768", "--workload", str(W / "openrouter_mix_v1.json"), "--recs", str(recs),
        "--meta", str(recs.with_suffix(".meta.json")), "--metrics-urls", MU, "--launch-flags", arm], stdout=open(d / "load.log", "w"), stderr=subprocess.STDOUT, timeout=dur + 2400).returncode
    score.DUR_S = float(dur); s = {"kind": "busy", "arm": arm, "n": users, "seed": seed, "dur": dur, "rc": rc} | score.score(recs, P)
    s["pass"] = min(s["decode_tok_s_user_all"], s["decode_tok_s_user_steady"]) >= 100 and s["ttft_p50_s"] < 1.3 and s["ttft_p95_s"] <= 2.0 and s["failed_or_cut"] <= 0.03 * s["requests"]
    return save(s)["pass"]


def mix(arm, n, seed, dur, warm=90):
    if ("mix", arm, n, seed, dur) in SEEN: return SEEN["mix", arm, n, seed, dur]
    d = OUT / f"mix-{arm}-n{n}-s{seed}-d{dur}"; d.mkdir(exist_ok=True); ps = []; warm = 5 if MOCK else warm
    for k in range(8):
        m = n // 8 + (k < n % 8)
        if not m: continue
        ps.append(subprocess.Popen([sys.executable, "-B", "-u", str(Q / "mix_load.py"), "--host", "127.0.0.1", "--port", str(RP), "--sessions", str(m),
            "--recs", str(d / f"p{k}.jsonl"), "--meta", str(d / f"p{k}.meta.json"), "--mix", str(Q / "openrouter_mix_v1.json"), "--seed", str(1000 * (seed + 1) + k),
            "--warmup", str(warm), "--dur", str(dur), "--model", MODEL, "--gpus", str(2 * NC), "--engine", "specpilot" if arm == "recipe" else "vllm", "--req-timeout", "480"]
            + (["--metrics-urls", MU] if k == 0 else []), stdout=open(d / f"p{k}.log", "w"), stderr=subprocess.STDOUT))
    end = time.time() + warm + dur + 900
    while any(p.poll() is None for p in ps):
        if time.time() > end: [p.kill() for p in ps]; log("mix timeout", d.name)
        time.sleep(2)
    if any(p.returncode for p in ps): log("LOAD RC", [p.returncode for p in ps], (d / "p0.log").read_text()[-400:])
    rows = [r for f in d.glob("p?.jsonl") for r in map(json.loads, f.read_text().splitlines()) if r.get("t_start") is not None and r["t_start"] >= 0]
    good = [r for r in rows if r["ok"] and r.get("t_first") and r["t_end"] > r["t_first"]]; w = [r for r in good if r["t_end"] <= dur]
    ttft = [r["t_first"] - r["t_start"] for r in good]; sp = [score.speed(r) for r in good if r["out_tokens"] > 20]; errs = {}
    for r in rows:
        for e in (r.get("errs") or []) + ([str(r.get("net_err") or r.get("status"))] if not r["ok"] else []):
            e = re.sub(r"\d+", "N", str(e))[:90]; errs[e] = errs.get(e, 0) + 1
    out = sum(r["out_tokens"] for r in w); inp = sum(r["prompt_tokens"] for r in w); c = sum(min(r.get("cached_tokens") or 0, r["prompt_tokens"]) for r in w)
    s = {"kind": "mix", "arm": arm, "n": n, "seed": seed, "dur": dur, "requests": len(rows), "failed": sum(not r["ok"] for r in rows), "errs": errs,
         "out_tok_s": round(out / dur), "in_tok_s": round(inp / dur), "cached": round(c / max(1, inp), 3)}
    if good and sp:
        s |= {"tok_s_user_p50": round(score.pct(sp, 50), 1), "tok_s_user_p05": round(score.pct(sp, 5), 1), "ttft_p50": round(score.pct(ttft, 50), 3), "ttft_p95": round(score.pct(ttft, 95), 3)}
        s |= {"rev_" + p["name"]: round(3600 / dur / 1e6 * (out * p["usd_per_1m_out"] + (inp - c) * p["usd_per_1m_in"] + c * p["usd_per_1m_cached"]), 2) for p in P}
    s["pass"] = bool(good and sp) and s["tok_s_user_p50"] >= 100 and s["ttft_p50"] < 1.3 and s["ttft_p95"] <= 2.0 and s["failed"] <= 0.03 * len(rows)
    return save(s)["pass"]


def best(kind, arm, first, step, dur):
    """Most users inside the limits: short search on seed 0 up or down from `first`, then two long confirming seeds."""
    f = {"busy": busy, "mix": mix}[kind]; n = first; top = None
    if f(arm, n, 0, dur):
        top = n
        while not (MOCK and top >= first + step) and f(arm, top + step, 0, dur): top += step
    else:
        while n - step > 0 and top is None:
            n -= step
            if f(arm, n, 0, dur): top = n
    while top and not all([f(arm, top, s, D_C) for s in (0, 1)]):
        log(kind, arm, top, "failed its confirming runs"); top = top - step if top > step else None
    log("BEST", kind, arm, top); return top


def main():
    for arm in sys.argv[1:] or ARMS:
        ps = []
        try:
            boot(arm, ps); (bu, bs), (mn, ms) = START[arm]
            if MOCK: bu, bs, mn, ms = 8, 4, 16, 8
            if SMOKE: busy(arm, bu // 4, 7, 60); mix(arm, mn // 4, 7, 60, 30); continue
            busy(arm, bu, 7, 24 if MOCK else 60)  # warm-up, not used
            best("busy", arm, bu, bs, D_S)
            best("mix", arm, mn, ms, D_M)
            for s in (0, 1): busy(arm, 12 if MOCK else 164, s, D_S)  # same load for every engine
            for s in (0, 1): mix(arm, 24 if MOCK else 440, s, D_M)  # same load for every engine
        except Exception as e: log(arm, "ERROR", repr(e))
        finally:
            try: stop(ps)
            except Exception as e: log(arm, "ERROR", repr(e))
    log("ALL DONE")


if __name__ == "__main__": main()
