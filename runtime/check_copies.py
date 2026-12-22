#!/usr/bin/env python3
"""Verify that N serving copies ran, from /metrics engine labels (never the init log line).

usage: check_copies.py --copies N [--min-share F] [--allow-cumulative] METRICS_END [METRICS_END ...]
  One vLLM with --data-parallel-size N: pass its one metrics_cX_end.txt; expect engine="0".."N-1".
  N separate servers: pass one metrics_cX_end.txt per server; each is counted as its own copy source.
served = end - start from the matching *_start.txt; a missing start file FAILs unless --allow-cumulative.
Only literal engine="N"/dp_rank="N" labels count; a file mixing labelled and unlabelled counters FAILs.
A copy counts only if it finished > 0 requests. Exit 0 = PASS, 1 = FAIL, 2 = bad input. Prints one JSON line.
"""
import json, os, re, sys

# vLLM: vllm:request_success_total{engine="N",finished_reason=..}; SGLang 1.0: sglang:num_requests_total{..,dp_rank="N"}
# (metrics_collector.py:1644; needs --enable-metrics). Label-less lines count as copy 0.
LINE = re.compile(r'^(?:vllm:request_success_total|sglang:num_requests_total)(?:\{([^}]*)\})?\s+([0-9.eE+-]+)\s*$')
ENG = re.compile(r'(?<![\w])(?:engine|dp_rank)="(\d+)"')  # literal label only (not other_engine=)


def served(path):
    """{engine: count}. Raises ValueError when labelled and unlabelled lines mix (which would count
    one server as two copies)."""
    out, kinds = {}, set()
    if not os.path.exists(path):
        return out
    for l in open(path, errors="replace"):
        m = LINE.match(l)
        if not m:
            continue
        e = ENG.search(m.group(1) or "")
        kinds.add(bool(e))
        k = e.group(1) if e else "0"
        out[k] = out.get(k, 0.0) + float(m.group(2))
    if len(kinds) > 1:
        raise ValueError(f"{path}: labelled and unlabelled request counters mixed")
    return out


def check(files, copies, min_share, allow_cumulative=False):
    per = {}
    for f in files:
        try:
            end = served(f)
            sf = f[:-len("_end.txt")] + "_start.txt" if f.endswith("_end.txt") else None
            start = served(sf) if sf else {}
        except ValueError as e:
            return {"ok": False, "why": str(e)}
        if not end:
            return {"ok": False, "why": f"no vllm:request_success_total / sglang:num_requests_total in {f} (sglang: --enable-metrics?)"}
        if not allow_cumulative and not (sf and os.path.exists(sf)):
            return {"ok": False, "why": f"no matching _start.txt for {f}: cumulative counts cannot prove this cell (--allow-cumulative to override)"}
        src = f if len(files) > 1 else ""
        for k, v in end.items():
            per[f"{src}#{k}" if src else k] = v - start.get(k, 0.0)
    live = {k: v for k, v in per.items() if v > 0}
    tot = sum(live.values())
    share = (min(live.values()) / (tot / len(live))) if live else 0.0
    r = {"copies_expected": copies, "copies_live": len(live), "copies_seen": len(per),
         "requests": {k: round(v) for k, v in sorted(per.items())}, "min_share_of_mean": round(share, 3)}
    if len(per) != copies:
        r.update(ok=False, why=f"{len(per)} engines in /metrics, expected {copies}")
    elif len(live) != copies:
        r.update(ok=False, why=f"only {len(live)} of {copies} copies finished requests")
    elif share < min_share:
        r.update(ok=False, why=f"one copy got {share:.2f} of the mean load (< {min_share})")
    else:
        r.update(ok=True, why="")
    return r


def main(argv):
    if "--copies" not in argv:
        print(__doc__); return 2
    i = argv.index("--copies"); copies = int(argv[i + 1]); rest = argv[:i] + argv[i + 2:]
    min_share = 0.5
    if "--min-share" in rest:
        j = rest.index("--min-share"); min_share = float(rest[j + 1]); rest = rest[:j] + rest[j + 2:]
    if not rest:
        print(__doc__); return 2
    allow = "--allow-cumulative" in rest
    rest = [x for x in rest if x != "--allow-cumulative"]
    r = check(rest, copies, min_share, allow)
    print(json.dumps(r))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
