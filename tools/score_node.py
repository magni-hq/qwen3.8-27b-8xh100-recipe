#!/usr/bin/env python3
"""Recompute the whole-node comparison from measurements/vs-vllm-node (busy-* = every user busy, mix-* = real traffic).

File names: WORKLOAD-ENGINE-LOAD-sSEED-dSECONDS. A run passes with 100 tok/s per user, first token within 1.3 s
typically and 2 s for the slowest 1 in 20, and at most 3% failed or cut answers.
"""
import gzip
import json
import re

import score
from score import ROOT, pct, speed


def mix(rows, dur, prices):
    good = [r for r in rows if r["ok"] and r.get("t_first") and r["t_end"] > r["t_first"]]
    done = [r for r in good if r["t_end"] <= dur]
    ttft = [r["t_first"] - r["t_start"] for r in good]
    out = sum(r["out_tokens"] for r in done)
    cached = sum(min(r.get("cached_tokens") or 0, r["prompt_tokens"]) for r in done)
    fresh = sum(r["prompt_tokens"] for r in done) - cached
    res = {"requests": len(rows), "failed_or_cut": sum(not r["ok"] for r in rows), "output_tok_s": round(out / dur),
           "tok_s_user": round(pct([speed(r) for r in good if r["out_tokens"] > 20], 50), 1),
           "ttft_p50_s": round(pct(ttft, 50), 3), "ttft_p95_s": round(pct(ttft, 95), 3)}
    for p in prices:
        res["revenue_" + p["name"]] = round(3600 / dur / 1e6 * (
            out * p["usd_per_1m_out"] + fresh * p["usd_per_1m_in"] + cached * p["usd_per_1m_cached"]), 2)
    return res


def busy(text, dur, prices, tmp):
    tmp.write_text(text)
    score.DUR_S = float(dur)
    r = score.score(tmp, prices)
    r["tok_s_user"] = min(r["decode_tok_s_user_all"], r["decode_tok_s_user_steady"])
    good = [x for x in map(json.loads, text.splitlines()) if x["t_start"] >= 0 and score.earns(x)]
    r["tok_s_slowest_1_in_20"] = round(pct([speed(x) for x in good], 5), 1)
    return r


def main():
    import tempfile
    from pathlib import Path
    prices = json.loads((ROOT / "measurements/prices.json").read_text())["points"]
    with tempfile.TemporaryDirectory() as d:
        for path in sorted((ROOT / "measurements/vs-vllm-node").glob("*.jsonl.gz")):
            name = path.name.split(".")[0]
            dur = int(re.search(r"-d(\d+)$", name)[1])
            text = gzip.open(path, "rt").read()
            if name.startswith("busy"):
                r = busy(text, dur, prices, Path(d) / "rows.jsonl")
            else:
                r = mix([x for x in map(json.loads, text.splitlines()) if x["t_start"] >= 0], dur, prices)
            keys = ("requests", "failed_or_cut", "output_tok_s", "tok_s_user", "tok_s_slowest_1_in_20", "ttft_p50_s",
                    "ttft_p95_s", "revenue_openrouter_median", "revenue_openrouter_list")
            ok = r["tok_s_user"] >= 100 and r["ttft_p50_s"] <= 1.3 and r["ttft_p95_s"] <= 2 \
                and r["failed_or_cut"] <= 0.03 * r["requests"]
            print(json.dumps({"run": name, **{k: r[k] for k in keys if k in r}, "pass": ok}))


if __name__ == "__main__":
    main()
