#!/usr/bin/env python3
"""Recompute the real-traffic table from measurements/real-traffic."""
import gzip
import json

from score import ROOT, pct, speed

DUR = {"crash": 900, "soak": 7200}


def main():
    prices = json.loads((ROOT / "measurements/prices.json").read_text())["points"]
    for path in sorted((ROOT / "measurements/real-traffic").glob("*.jsonl.gz")):
        name = path.name.split(".")[0]
        dur = DUR.get(name, 300)
        rows = [r for r in map(json.loads, gzip.open(path, "rt")) if r["t_start"] >= 0]
        good = [r for r in rows if r["ok"] and r.get("t_first") and r["t_end"] > r["t_first"]]
        done = [r for r in good if r["t_end"] <= dur]
        ttft = [r["t_first"] - r["t_start"] for r in good]
        out = sum(r["out_tokens"] for r in done)
        cached = sum(min(r.get("cached_tokens") or 0, r["prompt_tokens"]) for r in done)
        fresh = sum(r["prompt_tokens"] for r in done) - cached
        res = {"run": name, "requests": len(rows), "failed": sum(not r["ok"] for r in rows),
               "empty_or_stray_tag": sum(bool(r.get("errs")) for r in rows), "output_tok_s": round(out / dur),
               "tok_s_user_p50": round(pct([speed(r) for r in good if r["out_tokens"] > 20], 50), 1),
               "ttft_p50_s": round(pct(ttft, 50), 3), "ttft_p95_s": round(pct(ttft, 95), 3)}
        for p in prices:
            res["revenue_" + p["name"]] = round(3600 / dur / 1e6 * (
                out * p["usd_per_1m_out"] + fresh * p["usd_per_1m_in"] + cached * p["usd_per_1m_cached"]), 2)
        print(json.dumps(res))


if __name__ == "__main__":
    main()
