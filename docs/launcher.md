# Launcher reference

`serve.sh` calls `repro.sh` with the default build, `v1-sp-4x2-fp8kv-u164`. This page lists every build and option. Run the commands from the repository root.

- **Dependencies:** Python 3.10+ stdlib, Docker with NVIDIA Container Toolkit (`--gpus`). Zero external Python packages, zero repository checkouts, zero cloud CLI or IAM credentials required.
- **Builds in `best_build.json`:**
  - `v1-current` / `v1-vllm-tp2-dflash2` (vLLM alternative): `vLLM 0.34.0` + `RedHatAI/Qwen3.8-27B-speculator.dflash2@2981a6bd815c` (`num_speculative_tokens: 4`, BF16 KV cache), 4x2 TP=2 default (`--tp 1|2|4|8` override supported with Docker CSV-quoted `--gpus '"device=..."'`), `--max-num-seqs 256`, 262144 default context, `--gpu-memory-utilization` omitted by default (preserving vLLM's default KV memory fraction (0.9) without passing `--gpu-memory-utilization`; overridable via `--gpu-memory-utilization`), prefix caching enabled, `--mamba-ssm-cache-dtype float32`, `--enable-prompt-tokens-details`, `--reasoning-parser qwen3`, `--enable-auto-tool-choice --tool-call-parser qwen3_coder`, `--allowed-media-domains none.invalid`, `VLLM_USAGE_STATS_DISABLED=1`, offline-staged drafter mount (`/models/drafter/snapshots/<rev>`), `least-homes` sticky router (`--balance 12`, uncapped by default via `max_open_per_replica: 0`, `--ready-timeout 10`).
  - `v1-rollback`: Verified stock `vLLM 0.34.0` emergency rollback without drafter (8x1 TP=1 default, `--tp 2|4|8` supported, `--max-num-seqs 256`, 262144 default context, `--gpu-memory-utilization` omitted by default, prefix caching enabled, `--reasoning-parser qwen3`, `--enable-auto-tool-choice --tool-call-parser qwen3_coder`, `--allowed-media-domains none.invalid`, `VLLM_USAGE_STATS_DISABLED=1`, sticky prefix router `--ready-timeout 10`).
  - `v1-specpilot-dflash2`: SpecPilot V1 with DFlash2 drafter (`z-lab/Qwen3.8-27B-DFlash2@50307d4c4cde`), 8x1 TP=1 default (`--tp 2|4|8` layout override supported for 4x2/2x4/1x8 with Docker CSV-quoted `--gpus '"device=..."'`), 32 users/GPU, 262144 default context (`--max-model-len` overridable, e.g. `8192` or `10240`), radix prefix cache enabled (`--max-mamba-cache-size 64`, `--max-total-tokens` overridable), `--reasoning-parser qwen3`, `--tool-call-parser qwen3_coder`, `SPECPILOT_K001_SAMPLE=1` enforced, `CPATH` set for CUDA 13 / cuDNN headers (`cusparse.h`), wave boot (GPU 0 warms caches alone, then GPUs 1-7 launch concurrently), per-GPU JIT caches, sticky prefix router (`--ready-timeout 7`, `--stall-s 60` overridable via `--stall-s`).
  - `v1-specpilot-dspark`: SpecPilot V1 with DSpark drafter (`RadixArk/Qwen3.8-27B-DSpark@b9a5dbdf03bc`), 8x1 TP=1 default (`--tp 2|4|8` layout override supported with Docker CSV-quoted `--gpus '"device=..."'`), 32 users/GPU, 262144 default context, radix prefix cache enabled (`--max-mamba-cache-size 64`, `--max-total-tokens` overridable), `--reasoning-parser qwen3`, `--tool-call-parser qwen3_coder`, `SPECPILOT_K001_SAMPLE=1` enforced, `CPATH` set for CUDA 13 / cuDNN headers (`cusparse.h`), wave boot, per-GPU JIT caches, sticky prefix router (`--ready-timeout 7`, `--stall-s 60` overridable via `--stall-s`). Note: upstream drafter weights declare license `other` with no `LICENSE` file; obtain an explicit grant before redistributing weights.
  - `v1-specpilot-bf16kv-candidate` / `v1-vllm035-candidate` / `v1-sglang100-candidate`: Unpromoted candidate builds (require `--allow-candidate`). `v1-specpilot-bf16kv-candidate` configures 8x1 SpecPilot DFlash2 with BF16 KV cache (`--kv-cache-dtype auto`, `--max-total-tokens 262144`, `--chunked-prefill-size 2048`, `--max-mamba-cache-size 64`, `--mamba-radix-cache-strategy extra_buffer_lazy`).
  - `v1-sp-4x2-fp8kv-u164` (default): the release build. Same as the 140-user build below, with `--max-mamba-cache-size 272` and `--schedule-policy hrrn`. Not a candidate, so it needs no `--allow-candidate`.
  - `v1-sp-4x2-fp8kv-u140`: Superseded candidate (requires `--allow-candidate`). SpecPilot 4x2 TP=2 DFlash2 with FP8 E4M3 KV, 56 users/replica, `--max-total-tokens 2097152`, lazy extra-buffer mamba radix cache, `least-homes-work` router. It needs a KV-scale calibration overlay: pass `--target-overlay-dir DIR`, where DIR holds `kv_scales.safetensors` and `model.safetensors.index.json` matching the SHA-256 values pinned in `best_build.json` (`target_overlay.files`). `repro.py` checks both SHAs. It also checks that the overlay index keeps every base `weight_map` entry unchanged and adds keys only for pinned files. It then builds `WORKDIR/weights/target-overlay-<hash>`, which holds the pinned files plus read-only links into the base snapshot. The base snapshot is mounted at `/models/target-src:ro` and the overlay at `/models/target:ro` (`--model-path /models/target`). Builds without `target_overlay` refuse the flag.
- **Third-party licenses & notices:** See `notices/THIRD_PARTY_NOTICES.md` and `notices/SHA256SUMS` (bundled by `--make-bundle`).

## Quick Start (Clean 8xH100 Box)

Run the vLLM alternative (`v1-current`: `vLLM 0.34.0` 4x2 TP=2 BF16-KV + RedHatAI DFlash2 k=4, `least-homes` sticky router `--balance 12`, uncapped by default), verify all 4 TP=2 copies + multi-turn greedy + sampled SSE, and keep serving on `http://127.0.0.1:8000/v1`:

```bash
./repro.sh --build v1-current --keep-running
```

Run SpecPilot V1 (DFlash2 or DSpark) with `--specpilot-tree` pointing to a full SpecPilot `sglang` tree containing `python/sglang/__init__.py` (repo root) or `sglang/__init__.py` (python root) plus `sglang/srt/speculative/{specpilot_k001_sample.py,specpilot_api_guard.py}` (flat overlays are rejected):

```bash
./repro.sh --build v1-specpilot-dflash2 --specpilot-tree /path/to/specpilot --keep-running
```

When running with a host-mounted SpecPilot virtual environment (containing `venv/bin/python` and CUDA 13 / cuDNN headers), pass `--specpilot-venv /path/to/specpilot-venv` (mounted read-only at `/opt/specpilot-venv`, overriding the container entrypoint and default `PATH`/`LD_LIBRARY_PATH`/`VIRTUAL_ENV`/`CUDA_HOME`; `CPATH` is configured on both DFlash2 and DSpark and remains overridable via `--env CPATH=...`). Pass `--max-model-len` (default `262144`, e.g. `10240`), `--max-total-tokens` (SpecPilot/SGLang KV pool size; pass `0` to omit `--max-total-tokens` and auto-size KV via `--mem-fraction-static`), `--language-model-only` (skip multimodal vision encoder weights to reclaim KV memory), `--kv-cache-dtype` (e.g. `auto`, `fp8_e4m3`), `--chunked-prefill-size` (e.g. `2048`), `--mamba-radix-cache-strategy` (e.g. `extra_buffer_lazy`), `--schedule-policy` (SpecPilot/SGLang scheduler policy, e.g. `hrrn`, `fcfs`, `lpm`), `--tp 1|2|4|8` (layout override: `8x1`, `4x2`, `2x4`, `1x8`), or `--gpus <csv/cpulist>` (e.g. `--copies 1 --tp 2 --gpus 6,7 --no-pin` to target specific GPU indices on a shared node, binding replica ports at `base_port + first_gpu_id`) when tuning context/layout/placement. `SGLANG_HEALTH_CHECK_TIMEOUT` is omitted by default (SGLang 20s default) and values `< 20` are refused.

Switch to DSpark:

```bash
./repro.sh --build v1-specpilot-dspark --specpilot-tree /path/to/specpilot --keep-running
```

Hybrid deployment (`--stock-fallback-replicas N`) splits the last `N` replicas onto stock vLLM (which intentionally omits SpecPilot/SGLang-only `--schedule-policy` on those fallback replicas) and routes `logprobs`/unsupported requests to them via `runtime/router.py --stock-replicas` (still fail-closed if `--stock-replicas` is absent from `runtime/router.py`). `runtime/router.py` binds `--router-host` (default `127.0.0.1`; non-loopback hosts such as `--router-host 0.0.0.0` require `CLIENT_API_KEY` — or a custom env var named via `--client-api-key-env` — to be set for Bearer auth on `/v1/*` and `/router/stats`, failing closed unless `--allow-unauthenticated-remote` is explicitly passed; `/ready` stays unauthenticated for health probes and inbound client `Authorization` headers are stripped before upstream relay), supports `--router-policy` (`prefix`, `prefix-work`, `least-homes` with hit/miss skew guards, `least-homes-work` with HoL-aware cold placement tuned by `--router-work-open-weight` defaulting to `500`, `round-robin`, `mode-affinity`), sets `--router-home-ttl-s` (default `600`s on 4x2 TP=2 builds) while keeping deep stale warm prefix matches (`>= 16` blocks) sticky within the balance cap instead of spilling cold, enforces line-anchored SSE `[DONE]` framing, enforces `--stall-s` hung-stream ejection (default `60`s on SpecPilot, `0` on stock vLLM/SGLang; override with `--stall-s`), clears prefix blocks on down/stalled replicas, tracks per-replica `stalls` (`stalls_total == 0` required in verification) and `homes` (`homes_total`), and bounds per-replica in-flight concurrency via `--router-max-open-per-replica` (manifest `router.max_open_per_replica` defaults to `0`/uncapped across all builds including 4x2 TP=2 `v1-current` / `v1-vllm-tp2-dflash2` and `v1-rollback`, matching measured V88; pass a positive integer to enforce a per-replica cap with HTTP `429` + `Retry-After` under overload).

Emergency live rollback to stock `vLLM 0.34.0` (cleanly stops the running fleet recorded in `--workdir` before starting the rollback build):

```bash
./repro.sh --build v1-rollback --replace-running --keep-running
```

Stop a running fleet cleanly:

```bash
./repro.sh --stop
```

## Weight Staging Modes

- **Hugging Face (default, `--source hf`):** Pulls pinned 40-hex commit snapshots for target (and drafter for speculative builds) inside the pinned container image. Set `HF_TOKEN` only if your mirror requires authentication.
- **Local directory (`--source local`):** Mounts pre-staged snapshot directories read-only (`v1-current` requires both target and drafter snapshots; use `--build v1-rollback` for no-drafter stock vLLM):
  ```bash
  ./repro.sh --build v1-current --source local --weights-dir /data/Qwen3.8-27B-FP8 --drafter-dir /data/Qwen3.8-27B-speculator.dflash2 --keep-running
  ```
- **Presigned HTTPS archive (`--source http`):** Downloads and safely extracts `.tar.gz` archives via Python stdlib `urllib` (no cloud CLI or IAM role needed):
  ```bash
  ./repro.sh --build v1-current --source http --weights-url https://... --drafter-url https://... --keep-running
  ```

## CPU Rehearsal & Bundle Packaging (No GPU Needed)

Inspect the exact validated pin plan, boot order, and Docker commands for the default build:

```bash
./serve.sh --dry-run --mock-8xh100
```

Run the end-to-end CPU clean-box rehearsal (mock engines + real vendored sticky router + multi-turn greedy + sampled SSE + `/metrics` copy check + forbidden log check):

```bash
./repro.sh --build v1-current --mock-clean-box --copies 4 --port 18000 --base-port 18100 --workdir /tmp/repro-mock
```

Build a clean, self-contained tarball bundle:

```bash
./repro.sh --make-bundle /tmp/qwen38-repro-bundle.tar.gz
```
