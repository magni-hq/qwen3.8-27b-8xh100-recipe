# Qwen3.8-27B on one 8xH100 node

One recipe for `Qwen/Qwen3.8-27B-FP8`: **164 busy users at 32k context, or 440 live sessions of real agent and chat traffic, on one node.**

## Against stock vLLM

Same 2 H100s, same load, vLLM v0.35.0 (latest on 2026-12-20). One node runs four of these 2-GPU copies.

| Per 2-GPU copy | This recipe | vLLM + drafter | Plain vLLM | Gain over plain | Gain over drafter |
|---|--:|--:|--:|--:|--:|
| Users served at 100+ tok/s each | **41** | 22 | 4 (8 was too many) | **6x to 10x** | **1.8x** |
| Output with 41 users | **3,859 tok/s** | 1,812 | 1,309 | **2.9x** | **2.1x** |
| Speed per user with 41 users | **104 tok/s** | 50 | 33 | **3.2x** | **2.1x** |
| Typical time to first token with 41 users | **0.38 s** | 17.0 s | 0.43 s | 1.1x | 45x |

Each number is the worse of two seeds. "Plain" is vLLM's defaults; "drafter" adds `RedHatAI/Qwen3.8-27B-speculator.dflash2` with 4 draft
tokens. The other vLLM user counts we tried (1 and 8 plain; 16, 18, 20 and 24 with the drafter) ran once. Output spreads each answer's tokens
over the time it streamed, because many plain vLLM answers outlast the window. Prompts: the 32k workload below. On this box our
engine used its bundled CUDA 13.0 tools, because it shared vLLM's container image.

## Against stock vLLM, real traffic

Same 2 H100s, same agent and chat mix as below, same seeds. Each engine served one copy alone, without our router.

| Per 2-GPU copy | This recipe | vLLM + drafter | Plain vLLM | Gain over plain | Gain over drafter |
|---|--:|--:|--:|--:|--:|
| Live sessions inside the limits | **94** | 70 | 30 | **3.1x** | **1.3x** |
| Typical speed per user at 110 sessions | **186 tok/s** | 70 | 41 | **4.5x** | **2.7x** |
| Slowest 1 in 20 first tokens at 110 sessions | 3.6 s | 21.0 s | 2.0 s | 0.6x | 5.9x |
| Revenue at 110 sessions, median prices | **$18.53/h** | $17.07 | $14.56 | 1.3x | 1.1x |

Limits: 100 tok/s per user, first token within 1.3 s typically and 2 s for the slowest 1 in 20, both seeds. Each number is the worse of
two seeds. Revenue grows only 1.1x to 1.3x because these users pause between turns: there is not much more work to sell, but each user gets
it 3x to 4x faster. Alone, one copy holds 94 sessions. Four copies behind the router held 440 (110 each), so the router helps; we did not
run vLLM behind a router. Raw rows: [measurements/vs-vllm-real-traffic](measurements/vs-vllm-real-traffic).

## Whole node, every user busy

| 164 users, 32k context | Worst of 7 runs |
|---|--:|
| Output | **17,014 tok/s** |
| Typical speed per user | **106 tok/s** |
| Speed of the slowest 1 in 20 answers | 73 tok/s |
| Time to first token, typical / slowest 1 in 20 | 0.32 s / 1.44 s |
| Failed or cut answers | 19 of 6,425 (0.3%, all runs) |
| Revenue, median OpenRouter prices | **$139.62 per node-hour** (estimate) |
| Revenue, OpenRouter list prices | $225.51 per node-hour (estimate) |

Prompts: fixed-length 32k multi-turn chats, about 28,700 prompt and 5,200 output tokens a request, thinking on, temperature 0.6, about 28%
expecting a tool call. Each user sends the next turn as soon as the last one ends. Four runs measured the engine on 2026-12-18 and 19;
three measured this package on 2026-12-20, the last one after 4.5 hours of other tests.

## Whole node, real traffic

| 440 live sessions, 2 hours | Result |
|---|--:|
| Failed requests | **0 of 53,543** |
| Output / input | 2,933 / 218,009 tok/s |
| Typical speed per user | 242 tok/s |
| Time to first token, typical / slowest 1 in 20 | 0.25 s / 1.62 s |
| Revenue, median / list OpenRouter prices | **$79.22** / $158.94 per node-hour (estimate) |

Prompts: an OpenRouter-style mix of real code agents and chats, up to 175k tokens, with the pauses real users make. Limits: 100 tok/s per
user, first token within 1.3 s typically and 2 s for the slowest 1 in 20. 520 sessions broke the 2 s limit; 800 overload the node.

**Crash test:** we killed one of the four engine copies at 440 sessions. 0 of 6,804 requests failed, and the copy was serving again after 93 s.
For those 15 minutes the slowest 1 in 20 first tokens took 2.4 s.

Revenue counts valid answers only, at 2026-12-17 prices ([prices.json](measurements/prices.json)). Subtract your own node cost: at
$20.60/h, full load leaves $119.02 and real traffic leaves $58.62 per node-hour at median prices.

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
- The raw rows of the lowest 164-user run were overwritten by a later run. Its scores are in
  [package-proof.log](measurements/package-proof.log) (08:15Z); the other six rebuild from raw rows.

## Check it yourself

```bash
python3 tools/score.py                           # 164-user table
python3 tools/score.py measurements/vs-vllm      # vLLM table
python3 tools/score_real.py                      # real-traffic table
./fetch.sh && python3 tools/check_parity.py   # packaged launch = measured launch
python3 -I -B test_repro.py      # launcher and router tests, no GPU needed
```

Licence: [LICENSE.md](LICENSE.md). Third-party licences: [notices/THIRD_PARTY_NOTICES.md](notices/THIRD_PARTY_NOTICES.md).
