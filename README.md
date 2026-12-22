# Qwen3.8-27B on one 8xH100 node

One recipe for `Qwen/Qwen3.8-27B-FP8`: **164 busy users at 32k context, 106 tok/s for the typical user, 17,215 output tok/s for the node.**

| 164 users, 32k context | Worst of 4 runs |
|---|--:|
| Output, whole node | **17,215 tok/s** |
| Typical speed per user | **106.3 tok/s** |
| Speed of the slowest 1 in 20 answers | 73 tok/s |
| Time to first token, typical | 0.32 s |
| Time to first token, slowest 1 in 20 | 1.28 s |
| Failed or cut answers | 11 of 3,656 requests (0.3%, all runs) |
| Revenue at full load, median OpenRouter prices | **$140.50 per node-hour** (estimate) |
| Revenue at full load, OpenRouter list prices | $226.24 per node-hour (estimate) |

Prompts: a fixed-length 32k multi-turn workload, about 28,700 prompt tokens and 5,200 output tokens a request, thinking on,
temperature 0.6, about 28% of requests expecting a tool call. 88-89% of prompt tokens were served from cache; the revenue
estimate bills 96% as cached, which gives the lower figure.
All 164 users send their next turn as soon as the last one ends, so about 162 requests run at once. About two thirds of answers
reach 100 tok/s. Measured 2026-12-18 and 2026-12-19 on 8xH100 SXM, two fresh starts with two seeds each, 240 s of load a run.

Revenue counts only valid answers, on a node that stays full, at 2026-12-17 prices ([prices.json](measurements/prices.json)).
With a node at $20.60/h that leaves about $119.90 per node-hour at median prices.

**Real traffic earns less per user.** Agent and chat users pause between turns. In a replay of an OpenRouter-style mix, 140 users on
an earlier setting of this recipe earned $28.02 per node-hour at list prices (one run). Plan by requests running at once, not by signed-in users.
 Put in your own prices and node cost:
every number above comes from `python3 tools/score.py` and the raw rows in [measurements/runs](measurements/runs).

## Run it

You need a Linux host with 8x H100 80GB SXM, NVIDIA driver 580 or newer (our H100 nodes ran 595.112.13), Docker with the NVIDIA Container Toolkit, Python 3.10+,
`gh`, `zstd`, and about 150 GB of free disk.

```bash
git clone https://github.com/magni-hq/qwen3.8-27b-8xh100-recipe && cd qwen3.8-27b-8xh100-recipe
./serve.sh
```

This downloads the engine and the pinned weights, checks their hashes, starts four copies and a router, sends test requests, and serves an
OpenAI-compatible API on `http://127.0.0.1:8000/v1`. The first start compiles kernels and took 17 minutes for one copy in
our test, downloads not included. Later starts take about 2 minutes.

| Command | What it does |
|---|---|
| `./serve.sh --stop` | Stop everything |
| `./serve.sh --rollback` | Switch to stock vLLM 0.34.0 on the same weights |
| `./serve.sh --dry-run --mock-8xh100` | Print the exact commands without starting anything |
| `CLIENT_API_KEY=... ./serve.sh --router-host 0.0.0.0` | Accept remote clients, with a bearer key |

All options are in [docs/launcher.md](docs/launcher.md).

## What is in it

- **Engine:** [SpecPilot](https://github.com/StargazerX0/SpecPilot) (built on SGLang), with our changes for two-GPU copies, FP8
  cache, sampling and cache eviction.
- **Layout:** 4 copies, 2 GPUs each, at most 56 running requests a copy.
- **Drafting:** `z-lab/Qwen3.8-27B-DFlash2` proposes 16 tokens as a tree; about 3.8 are accepted per step.
- **Cache:** FP8 KV with calibrated scales ([overlay](overlay)), 2M tokens and 272 linear-attention states a copy.
- **Scheduling:** requests that waited long relative to their size go first (`hrrn`). The router keeps each conversation on the copy that holds its
  cache and sends new work to the copy with the least to do.

## Known limits

- **Accuracy was not measured.** FP8 cache and the changed kernels can change answers. Run your own evaluation before customers use it.
- **Mixed traffic at 164 users is not proven.** A 1-hour mixed test returned HTTP 200 for all 15,832 requests but failed our
  stability check: 5 bad answers, 121 tool calls cut at the request's own token limit, and memory growth. It also kept
  only about 8 requests running on average, so it was not a full-load test.
- **The longest mixed test used a smaller setting:** 140 users, 4 hours, slowest 1 in 20 first tokens at 1.14 s on cached turns. It
  failed the same check (22 bad answers and 431 cut tool calls in about 53,800 requests, plus memory growth).
- **Host memory grows:** 52-85 MiB an hour per engine process and 39-84 MiB an hour for the router in our mixed tests. No run was
  longer than 4 hours. Watch it and plan restarts.
- **CLIENT-BOUND not ruled out.** We did not rerun with a second load generator. The engines kept 159 or more of 164 requests running
  throughout, so we expect the GPUs were the limit. If the generator was, the node can do more than the table says.
- **172 users is too many.** The cache fills, and the check for 100 tok/s per user fails.
- **Revenue is an estimate.** The split between new and cached input is modelled; the table uses the lower of two estimates.
- **This exact package has not been booted.** Its engine flags, settings, engine files and router are identical to the
  measured launch (`python3 tools/check_parity.py`). The same launcher passed a clean-machine start on 2 GPUs with the earlier
  140-user settings.
- No comparison with another engine is claimed.

## Check it yourself

```bash
python3 tools/score.py           # recompute the table from raw rows
./fetch.sh && python3 tools/check_parity.py   # packaged launch = measured launch
python3 -I -B test_repro.py      # launcher and router tests, no GPU needed
```

Licence: [LICENSE.md](LICENSE.md). Third-party licences: [notices/THIRD_PARTY_NOTICES.md](notices/THIRD_PARTY_NOTICES.md).
