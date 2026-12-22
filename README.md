# Qwen3.8-27B on one 8xH100 node

One recipe for `Qwen/Qwen3.8-27B-FP8`: **164 busy users at 32k context, or 440 live sessions of real agent and chat traffic, on one node.**

## Against vLLM, whole node

Same 8x H100 node type, same prompts, same limits, vLLM v0.35.0 (latest on 2026-12-20). Measured 2026-12-21. Every engine ran four 2-GPU copies
behind this package's router.

**Most load each engine holds inside the limits**

| Workload | Engine | Load | Output | Revenue per hour | Profit per hour | This recipe earns |
|---|---|--:|--:|--:|--:|--:|
| Every user busy | **This recipe** | **164 users** | 16,215 tok/s | **$133.34** | **$112.74** | |
| | vLLM + drafter | 88 users | 9,184 tok/s | $75.31 | $54.71 | **1.8x** |
| | Plain vLLM | 16 users | 1,550 tok/s | $12.74 | -$7.86 | **10.5x** |
| Real traffic | **This recipe** | **440 sessions** | 2,825 tok/s | **$75.65** | **$55.05** | |
| | vLLM + drafter | 400 sessions | 2,380 tok/s | $60.45 | $39.85 | **1.25x** |
| | Plain vLLM | 140 sessions | 783 tok/s | $19.30 | -$1.30 | **3.9x** |

**Same load on every engine**

| Load | Engine | Speed per user | First token, slowest 1 in 20 | Revenue per hour | Inside the limits? |
|---|---|--:|--:|--:|---|
| 164 busy users | **This recipe** | 106 tok/s | 1.7 s | $135.51 | Yes |
| | vLLM + drafter | 53 tok/s | 27.7 s | $60.72 | No |
| | Plain vLLM | 33 tok/s | 1.6 s | $32.85 | No |
| 440 sessions | **This recipe** | 215 tok/s | 2.2 s | $77.28 | One of two runs |
| | vLLM + drafter | 72 tok/s | 9.4 s | $69.58 | No |
| | Plain vLLM | 39 tok/s | 1.5 s | $54.93 | No |

Limits: 100 tok/s per user, first token within 1.3 s typically and 2 s for the slowest 1 in 20, at most 3% failed. Each number is the worse of two
seeds: 10-minute runs in the first table, 4 minutes (busy) or 5 (real traffic) in the second. Revenue uses median OpenRouter prices. Profit
subtracts $20.60/h for the node and assumes it stays full.

- **440 sessions is the edge for this recipe.** Both 10-minute runs passed. One of the two 5-minute runs missed the first-token limit, at 2.2 s.
- We raised the load in steps of 8 busy users (4 for plain vLLM) and 40 sessions (20 for plain vLLM), so true maximums can be slightly higher.
- Each engine had its own machine. For the drafter, 88 busy users passed on that machine; 96 failed two 10-minute runs on another.
- "Plain" is vLLM's defaults. "Drafter" adds `RedHatAI/Qwen3.8-27B-speculator.dflash2` with 4 draft tokens. This recipe ran inside vLLM's container
  image with its own bundled CUDA 13.0 tools.

Raw rows: [measurements/vs-vllm-node](measurements/vs-vllm-node). Earlier tests on one 2-GPU copy: [busy](measurements/vs-vllm),
[real traffic](measurements/vs-vllm-real-traffic).

## Whole node, every user busy

| 164 users, 32k context | Worst of 11 runs |
|---|--:|
| Output | **16,215 tok/s** |
| Typical speed per user | **103 tok/s** |
| Speed of the slowest 1 in 20 answers | 65 tok/s |
| Time to first token, typical / slowest 1 in 20 | 0.34 s / 1.98 s |
| Failed or cut answers | 41 of 11,830 (0.3%, all runs) |
| Revenue, median OpenRouter prices | **$133.34 per node-hour** (estimate) |
| Revenue, OpenRouter list prices | $215.54 per node-hour (estimate) |

Prompts: fixed-length 32k multi-turn chats, about 28,700 prompt and 5,200 output tokens a request, thinking on, temperature 0.6, about 28%
expecting a tool call. Each user sends the next turn as soon as the last one ends. Four runs measured the engine on 2026-12-18 and 19;
three measured this package on 2026-12-20, the last one after 4.5 hours of other tests. The four runs of 2026-12-21, on another node, are the ones
in the vLLM comparison, and one of them set the revenue above.

## Whole node, real traffic

| 440 live sessions, 2 hours | Result |
|---|--:|
| Failed requests | **0 of 53,543** |
| Output / input | 2,933 / 218,009 tok/s |
| Typical speed per user | 242 tok/s |
| Time to first token, typical / slowest 1 in 20 | 0.25 s / 1.62 s |
| Revenue, median / list OpenRouter prices | **$79.22** / $158.94 per node-hour (estimate) |

Prompts: an OpenRouter-style mix of real code agents and chats, up to 175k tokens, with the pauses real users make. Limits: 100 tok/s per
user, first token within 1.3 s typically and 2 s for the slowest 1 in 20. 480 sessions broke the 2 s limit (2.1 s); 800 overload the node. On another
node, two 10-minute runs at 440 sessions earned $75.65 and $78.12.

**Crash test:** we killed one of the four engine copies at 440 sessions. 0 of 6,804 requests failed, and the copy was serving again after 93 s.
For those 15 minutes the slowest 1 in 20 first tokens took 2.4 s.

Revenue counts valid answers only, at 2026-12-17 prices ([prices.json](measurements/prices.json)). Subtract your own node cost: at
$20.60/h, full load leaves $112.74 and real traffic leaves $55.05 per node-hour at median prices, using the lowest 10-minute runs.

## Run it

You need a Linux host with 8x H100 80GB SXM, NVIDIA driver 580 or newer (our H100 nodes ran 595.112.13), Docker with the NVIDIA Container Toolkit, Python 3.10+,
`gh`, `zstd`, and about 150 GB of free disk.

```bash
git clone https://github.com/magni-hq/qwen3.8-27b-8xh100-recipe && cd qwen3.8-27b-8xh100-recipe
./serve.sh
```

This downloads the engine and the pinned weights, checks their hashes, starts four copies and a router, sends test requests, and serves an
OpenAI-compatible API on `http://127.0.0.1:8000/v1`. The first start compiles kernels and took 25 minutes on our node, plus
5 minutes of downloads. Later starts took under 3 minutes. While it serves, a copy that dies or hangs is restarted by itself.

| Command | What it does |
|---|---|
| `./serve.sh --stop` | Stop everything |
| `./serve.sh --rollback` | Switch to stock vLLM 0.34.0 on the same weights |
| `./serve.sh --dry-run --mock-8xh100` | Print the exact commands without starting anything |
| `CLIENT_API_KEY=... ./serve.sh --router-host 0.0.0.0` | Accept remote clients, with a bearer key |

To start it with the machine, use [deploy/qwen38.service](deploy/qwen38.service). All options are in [docs/launcher.md](docs/launcher.md).

## What is in it

- **Engine:** [SpecPilot](https://github.com/StargazerX0/SpecPilot) (built on SGLang), with our changes for two-GPU copies, FP8
  cache, sampling and cache eviction.
- **Layout:** 4 copies, 2 GPUs each, at most 56 running requests a copy.
- **Drafting:** `z-lab/Qwen3.8-27B-DFlash2` proposes 16 tokens as a tree; about 3.8 are accepted per step.
- **Cache:** FP8 KV with calibrated scales ([overlay](overlay)), 2M tokens and 272 linear-attention states a copy.
- **Scheduling:** requests that waited long relative to their size go first (`hrrn`). The router keeps each conversation on the copy that holds its
  cache and sends new work to the copy with the least to do.

## Known limits

- **Accuracy was not compared with the original model.** FP8 cache and the changed kernels can change answers slightly.
- **About 1 in 800 real-traffic answers is imperfect:** 47 of 53,543 were empty (the model stopped while thinking) and 19 carried a stray
  `</think>` tag.
- **More than 164 busy users at 32k is too many.** At 172 the cache fills and speed falls under 100 tok/s.
- **Memory:** the whole fleet grew 0.8 GB over the 2-hour run, from 67.8 to 68.6 GB of host memory. No run was longer than 2 hours at this load.
- **Docker on all 8 GPUs was not tested.** The rental node could not run Docker, so the package ran there inside the same pinned image through a
  small shim. The launcher's Docker path passed on 2 GPUs with an earlier setting.
- **Revenue is an estimate.** At full load the split between new and cached input is modelled, and the lower of two estimates is shown.
- The raw rows of one 164-user run (17,014 tok/s) were overwritten by a later run. Its scores are in
  [package-proof.log](measurements/package-proof.log) (08:15Z); the other ten rebuild from raw rows.

## Check it yourself

```bash
python3 tools/score_node.py                      # whole-node vLLM comparison
python3 tools/score.py                           # 164-user runs before 2026-12-21
python3 tools/score.py measurements/vs-vllm      # earlier 2-GPU vLLM test
python3 tools/score_real.py                      # real-traffic table
./fetch.sh && python3 tools/check_parity.py   # packaged launch = measured launch
python3 -I -B test_repro.py      # launcher and router tests, no GPU needed
```

Licence: [LICENSE.md](LICENSE.md). Third-party licences: [notices/THIRD_PARTY_NOTICES.md](notices/THIRD_PARTY_NOTICES.md).
