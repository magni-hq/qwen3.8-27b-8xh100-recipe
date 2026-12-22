#!/usr/bin/env python3
"""Recompute every headline number from the raw request rows in measurements/runs.

Output and input rates use the middle half of each run: tokens of valid answers that END inside it,
divided by its length. As a check, output is also computed by spreading each answer's tokens evenly
over the time it streamed; the two should agree.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NODE_COST = 20.60
DUR_S = 240.0
CACHED_CAP = 27_600  # billed as cached: the lower-revenue of the two estimates


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, -(-len(xs) * q // 100) - 1))]


def earns(r):
    return bool(r["ok"]) and not r["malformed"] and not r["errs"] and not r["trunc_open_tool_call"] \
        and r.get("tool_parse_ok") is not False and not (r["finish_reason"] == "length")


def speed(r):
    return (r["out_tokens"] - 1) / (r["t_end"] - r["t_first"])


def median_of_users(rows):
    """Each user's median speed, then the median user."""
    users = {}
    for r in rows:
        users.setdefault(r["user_id"], []).append(speed(r))
    return pct([pct(v, 50) for v in users.values()], 50)


def score(path, prices):
    rows = [r for r in map(json.loads, path.read_text().splitlines()) if r["t_start"] >= 0]
    t0, t1 = min(r["t_start"] for r in rows), max(r["t_end"] for r in rows)
    lo, hi = t0 + (t1 - t0) / 4, min(t0 + 3 * (t1 - t0) / 4, DUR_S)
    win = [r for r in rows if lo <= r["t_end"] <= hi and earns(r)]
    sec = hi - lo
    out = sum(r["out_tokens"] for r in win) / sec
    cached = sum(min(CACHED_CAP, r["prompt_tokens"]) for r in win) / sec
    fresh = sum(r["prompt_tokens"] for r in win) / sec - cached
    spread = sum(speed(r) * max(0, min(hi, r["t_end"]) - max(lo, r["t_first"])) for r in rows
                 if earns(r) and r["t_end"] > r["t_first"]) / sec
    good = [r for r in rows if earns(r)]
    steady = [r for r in good if r["t_end"] <= DUR_S]
    ttft = [[r["t_first"] - r["t_start"] for r in g] for g in (good, steady)]
    res = {
        "run": path.stem, "requests": len(rows), "failed_or_cut": len(rows) - len(good),
        "output_tok_s": round(out), "output_tok_s_spread": round(spread),
        "decode_tok_s_user_all": round(pct(map(speed, good), 50), 1),
        "decode_tok_s_user_steady": round(median_of_users(steady), 1),
        "ttft_p50_s": round(max(pct(t, 50) for t in ttft), 3), "ttft_p95_s": round(max(pct(t, 95) for t in ttft), 3),
    }
    for p in prices:
        res["revenue_" + p["name"]] = round(3600 * (out * p["usd_per_1m_out"] + fresh * p["usd_per_1m_in"]
                                                    + cached * p["usd_per_1m_cached"]) / 1e6, 2)
    return res


def main():
    prices = json.loads((ROOT / "measurements/prices.json").read_text())["points"]
    runs = [score(p, prices) for p in sorted(Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "measurements/runs").glob("*.jsonl"))]
    for r in runs:
        print(json.dumps(r))
    if len(sys.argv) > 1:
        return
    low = {k: min(r[k] for r in runs) for k in runs[0] if k.startswith(("output", "decode", "revenue"))}
    low |= {k: max(r[k] for r in runs) for k in ("ttft_p50_s", "ttft_p95_s")}
    low["profit_openrouter_median"] = round(low["revenue_openrouter_median"] - NODE_COST, 2)
    print("WORST OF ALL RUNS", json.dumps(low))


if __name__ == "__main__":
    main()
