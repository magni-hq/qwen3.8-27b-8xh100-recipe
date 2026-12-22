"""Real-traffic mix on one 2x H100 copy: plain vLLM v0.35.0, vLLM + drafter, our recipe. Same box, same seeds."""
import json, os, re, signal, subprocess, sys, time, urllib.request
from pathlib import Path
W = Path("/w"); sys.path.insert(0, str(W)); import score
P = json.loads((W / "prices.json").read_text())["points"]; OUT = W / "out"; OUT.mkdir(exist_ok=True); Q = W / "q38n/orkit"
MODEL = "Qwen/Qwen3.8-27B-FP8"; REV = "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"; PORT = 8100; BASE = f"http://127.0.0.1:{PORT}"
# No --max-model-len: the model's own 262144 applies, as in our recipe. The mix has prompts up to about 175k tokens.
V = ["vllm", "serve", MODEL, "--revision", REV, "--tensor-parallel-size", "2", "--enable-prompt-tokens-details",
     "--reasoning-parser", "qwen3", "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--host", "127.0.0.1", "--port", str(PORT)]
DF2 = ["--max-num-seqs", "256", "--mamba-ssm-cache-dtype", "float32", "--speculative-config", json.dumps({"method": "dflash",
       "model": "RedHatAI/Qwen3.8-27B-speculator.dflash2", "revision": "2981a6bd815c90f128ebe1e54eefccd484ded5d2", "num_speculative_tokens": 4})]
o = json.loads((W / "ours.json").read_text())
CU = "/opt/specpilot-venv/venv/lib/python3.11/site-packages/nvidia/cu13"
ARMS = {"vllm": (V, {}), "vllm-drafter": (V + DF2, {}), "recipe": (o["argv"], o["env"] | {"CUDA_HOME": CU})}


def log(*a): print(time.strftime("%H:%M:%SZ", time.gmtime()), *a, flush=True)


def boot(arm):
    argv, env = ARMS[arm]
    base = {k: v for k, v in os.environ.items() if not k.startswith(("VLLM_", "SGLANG_", "SPECPILOT_"))}
    base |= {"HF_HUB_OFFLINE": "1", "HF_HOME": "/w/hf", "VLLM_HTTP_TIMEOUT_KEEP_ALIVE": "75", "VLLM_NO_USAGE_STATS": "1"} | env
    t = time.time(); p = subprocess.Popen(argv, env=base, stdout=open(OUT / f"{arm}.server.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
    while True:
        if p.poll() is not None: raise RuntimeError(f"server exited {p.returncode}")
        if time.time() - t > 2700: stop(p); raise RuntimeError("boot timeout")
        try:
            if urllib.request.urlopen(BASE + "/health", timeout=5).status == 200: break
        except OSError: pass
        time.sleep(3)
    log(arm, "ready after", round(time.time() - t), "s"); return p


def stop(p):
    for s in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(p.pid, s)
        except ProcessLookupError: break
        time.sleep(15)
    for _ in range(40):
        u = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
        if all(int(x) < 2000 for x in u): return
        time.sleep(3)
    raise RuntimeError("GPU memory still in use")


def mix(arm, n, seed, dur, warm=90):
    d = OUT / f"{arm}-n{n}-s{seed}-d{dur}"; d.mkdir(exist_ok=True); ps = []
    for k in range(2):
        ps.append(subprocess.Popen([sys.executable, "-B", "-u", str(Q / "mix_load.py"), "--host", "127.0.0.1", "--port", str(PORT), "--sessions", str(n // 2),
            "--recs", str(d / f"p{k}.jsonl"), "--meta", str(d / f"p{k}.meta.json"), "--mix", str(Q / "openrouter_mix_v1.json"), "--seed", str(1000 * (seed + 1) + k),
            "--warmup", str(warm), "--dur", str(dur), "--model", MODEL, "--gpus", "2", "--engine", "specpilot" if arm == "recipe" else "vllm", "--req-timeout", "480"]
            + (["--metrics-urls", BASE + "/metrics"] if k == 0 else []), stdout=open(d / f"p{k}.log", "w"), stderr=subprocess.STDOUT))
    end = time.time() + warm + dur + 900
    while any(p.poll() is None for p in ps):
        if time.time() > end: [p.kill() for p in ps]; log("mix timeout", d.name)
        time.sleep(2)
    if any(p.returncode for p in ps): log("LOAD RC", [p.returncode for p in ps], (d / "p0.log").read_text()[-400:])
    rows = [r for f in d.glob("p?.jsonl") for r in map(json.loads, f.read_text().splitlines()) if r.get("t_start") is not None and r["t_start"] >= 0]
    good = [r for r in rows if r["ok"] and r.get("t_first") and r["t_end"] > r["t_first"]]; w = [r for r in good if r["t_end"] <= dur]
    ttft = [r["t_first"] - r["t_start"] for r in good]; sp = [score.speed(r) for r in good if r["out_tokens"] > 20]
    errs = {}
    for r in rows:
        for e in (r.get("errs") or []) + ([str(r.get("net_err") or r.get("status"))] if not r["ok"] else []):
            e = re.sub(r"\d+", "N", str(e))[:90]; errs[e] = errs.get(e, 0) + 1
    out = sum(r["out_tokens"] for r in w); inp = sum(r["prompt_tokens"] for r in w); c = sum(min(r.get("cached_tokens") or 0, r["prompt_tokens"]) for r in w)
    s = {"arm": arm, "sessions": n, "seed": seed, "dur": dur, "requests": len(rows), "failed": sum(not r["ok"] for r in rows), "errs": errs,
         "in_flight": round(sum(min(r["t_end"], dur) - r["t_start"] for r in rows if r.get("t_end") and r["t_start"] < dur) / dur, 1),
         "out_tok_s": round(out / dur), "in_tok_s": round(inp / dur), "cached": round(c / max(1, inp), 3)}
    if good:
        s |= {"tok_s_user_p50": round(score.pct(sp, 50), 1), "tok_s_user_p05": round(score.pct(sp, 5), 1), "ttft_p50": round(score.pct(ttft, 50), 3), "ttft_p95": round(score.pct(ttft, 95), 3)}
        s |= {"rev_" + p["name"]: round(3600 / dur / 1e6 * (out * p["usd_per_1m_out"] + (inp - c) * p["usd_per_1m_in"] + c * p["usd_per_1m_cached"]), 2) for p in P}
    s["pass"] = bool(good) and s["tok_s_user_p50"] >= 100 and s["ttft_p50"] < 1.3 and s["ttft_p95"] <= 2.0 and s["failed"] <= 0.03 * len(rows)
    with open(OUT / "results.jsonl", "a") as f: f.write(json.dumps(s) + "\n")
    log("MIX", json.dumps(s)); return s["pass"]


def best(arm, at110):
    """Most sessions inside the limits on both seeds. Climb if 110 passes, else step down, then try the midpoint."""
    both = lambda n: all(mix(arm, n, s, 300) for s in (0, 1))
    lo, hi = (110, None) if at110 else (None, 110)
    for n in ((130, 150, 180, 220, 260) if at110 else (80, 60, 40, 20, 10, 4)):
        if both(n):
            lo = n
            if not at110: break
        else:
            hi = n
            if at110: break
    if lo and hi and hi - lo > 10:
        m = (lo + hi) // 4 * 2
        if both(m): lo = m
        else: hi = m
    log(arm, "BEST", lo, "first miss", hi)


if __name__ == "__main__":
    for arm in ("vllm", "vllm-drafter", "recipe"):
        p = None
        try:
            p = boot(arm); mix(arm, 20, 7, 60, 30)
            best(arm, all([mix(arm, 110, s, 600) for s in (0, 1)]))
        except Exception as e: log(arm, "ERROR", repr(e))
        finally:
            if p: stop(p)
    log("ALL DONE")
