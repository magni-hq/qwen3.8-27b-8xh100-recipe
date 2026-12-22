#!/usr/bin/env python3
"""One-command clean-box reproduction harness for Qwen3.8-27B-FP8 on 8xH100.

Self-contained: relies only on Python 3 stdlib, Docker with NVIDIA runtime,
and the vendored pure-stdlib helpers in ./runtime/. Zero host repo checkouts,
zero external pip installs, and zero hardcoded paths or buckets.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import datetime as dt
import hashlib
import http.server
import ipaddress
import json
import math
import os
import re
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = SCRIPT_DIR / "runtime"
DEFAULT_MANIFEST = SCRIPT_DIR / "best_build.json"

sys.dont_write_bytecode = True

if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

import check_copies  # noqa: E402
import pin_plan  # noqa: E402

DIGEST_RE = re.compile(r"^[^@\s]+@sha256:[0-9a-f]{64}$")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
SPECPILOT_REQUIRED_FILES: tuple[str, ...] = (
    "specpilot_k001_sample.py",
    "specpilot_api_guard.py",
)


def resolve_specpilot_tree_layout(specpilot_tree: Path) -> str:
    """Validate --specpilot-tree layout and return the container PYTHONPATH entry.

    Supported host layouts mounted read-only at /opt/specpilot:
    1. Repo root: <tree>/python/sglang/{__init__.py,srt/speculative/{files}} -> /opt/specpilot/python[:/opt/specpilot/lab]
    2. Python root: <tree>/sglang/{__init__.py,srt/speculative/{files}} -> /opt/specpilot

    A flat overlay (<tree>/{files}) is rejected: the engine imports
    sglang.srt.speculative.specpilot_k001_sample, so flat files on PYTHONPATH are
    never loaded and the image's stock sglang runs. A python root without
    sglang/__init__.py is rejected too: it is a namespace portion and the image's
    regular sglang package shadows it.
    """
    if not specpilot_tree.is_dir():
        raise ValueError(f"--specpilot-tree directory not found: {specpilot_tree}")

    def _is_full_python_root(root: Path) -> bool:
        spec_dir = root / "sglang" / "srt" / "speculative"
        return (root / "sglang" / "__init__.py").is_file() and all(
            (spec_dir / f).is_file() for f in SPECPILOT_REQUIRED_FILES
        )

    if _is_full_python_root(specpilot_tree / "python"):
        if (specpilot_tree / "lab").is_dir():
            return "/opt/specpilot/python:/opt/specpilot/lab"
        return "/opt/specpilot/python"
    if _is_full_python_root(specpilot_tree):
        return "/opt/specpilot"
    raise ValueError(
        f"--specpilot-tree {specpilot_tree} is not a SpecPilot sglang tree: need "
        f"python/sglang/__init__.py (repo root) or sglang/__init__.py (python root) plus "
        f"sglang/srt/speculative/{{{','.join(SPECPILOT_REQUIRED_FILES)}}}; "
        f"flat overlays are not imported by the engine"
    )


def router_supports_stock_replicas(runtime_dir: Path = RUNTIME_DIR) -> bool:
    """Return True iff the vendored router.py implements --stock-replicas split routing."""
    router_py = runtime_dir / "router.py"
    if not router_py.is_file():
        return False
    return "--stock-replicas" in router_py.read_text(encoding="utf-8", errors="replace")


def validate_specpilot_venv(specpilot_venv: Path) -> Path:
    """Validate --specpilot-venv host root contains venv/bin/python."""
    if not specpilot_venv.is_dir():
        raise ValueError(f"--specpilot-venv directory not found: {specpilot_venv}")
    py = specpilot_venv / "venv" / "bin" / "python"
    if not py.is_file():
        raise ValueError(
            f"--specpilot-venv {specpilot_venv} missing required interpreter: venv/bin/python"
        )
    return specpilot_venv.resolve()

# Generic patterns that must never appear in a customer-facing reproduction bundle.
FORBIDDEN_BUNDLE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("home_user_path", re.compile(r"/(?:home|Users)/[a-zA-Z0-9._-]+/")),
    ("account_id_12digit", re.compile(r"\b\d{12}\b")),
    ("object_bucket_uri", re.compile(r"\b[sS]3://[^\s\"']+")),
    ("cloud_instance_id", re.compile(r"\b(?:i|cr)-[0-9a-f]{8,17}\b")),
)

BUNDLE_FILES: tuple[str, ...] = (
    "README.md",
    "best_build.json",
    "repro.py",
    "repro.sh",
    "runtime/VENDORED.json",
    "runtime/affinity.py",
    "runtime/check_copies.py",
    "runtime/common.py",
    "runtime/pin_plan.py",
    "runtime/router.py",
    "runtime/scale.py",
)


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_vendored_runtime(runtime_dir: Path = RUNTIME_DIR) -> dict[str, str]:
    """Verify every vendored runtime file matches runtime/VENDORED.json bytes and sha256."""
    meta_path = runtime_dir / "VENDORED.json"
    if not meta_path.is_file():
        raise RuntimeError(f"missing vendored manifest: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise RuntimeError(f"invalid vendored manifest object in {meta_path}")
    files = meta.get("files")
    if not isinstance(files, dict) or not files:
        raise RuntimeError(f"empty files map in {meta_path}")
    verified: dict[str, str] = {}
    for name, info in sorted(files.items()):
        if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
            raise RuntimeError(f"invalid vendored filename in {meta_path}: {name!r}")
        if not isinstance(info, dict):
            raise RuntimeError(f"invalid vendored entry for {name} in {meta_path}")
        expected = info.get("sha256")
        if (
            not isinstance(expected, str)
            or len(expected) != 64
            or any(c not in "0123456789abcdef" for c in expected)
        ):
            raise RuntimeError(f"invalid vendored sha256 for {name} in {meta_path}: {expected!r}")
        expected_bytes = info.get("bytes")
        if isinstance(expected_bytes, bool) or not isinstance(expected_bytes, int) or expected_bytes < 0:
            raise RuntimeError(
                f"invalid vendored bytes for {name} in {meta_path}: {expected_bytes!r}"
            )
        fpath = runtime_dir / name
        if not fpath.is_file():
            raise RuntimeError(f"missing vendored runtime file: {fpath}")
        actual_bytes = fpath.stat().st_size
        if actual_bytes != expected_bytes:
            raise RuntimeError(
                f"vendored bytes mismatch for {name}: expected {expected_bytes}, got {actual_bytes}"
            )
        actual = sha256_file(fpath)
        if actual != expected:
            raise RuntimeError(
                f"vendored sha256 mismatch for {name}: expected {expected}, got {actual}"
            )
        verified[name] = actual
    return verified


def bundle_file_list(root: Path = SCRIPT_DIR) -> list[str]:
    """Return deterministic list of customer-shippable bundle files including notices/."""
    files = list(BUNDLE_FILES)
    notices_dir = root / "notices"
    if not notices_dir.is_dir():
        raise RuntimeError(f"missing required notices directory: {notices_dir}")
    for req in ("THIRD_PARTY_NOTICES.md", "SHA256SUMS"):
        req_path = notices_dir / req
        if req_path.is_symlink() or not req_path.is_file():
            raise RuntimeError(f"missing required notice file: notices/{req}")
    notice_files: list[str] = []
    for p in sorted(notices_dir.rglob("*")):
        if p.is_symlink():
            raise RuntimeError(f"refusing symlink in notices/: {p.relative_to(root).as_posix()}")
        if p.is_file():
            notice_files.append(p.relative_to(root).as_posix())
    return files + sorted(notice_files)


def scan_bundle_files(root: Path = SCRIPT_DIR) -> list[str]:
    """Return list of leak findings across customer-shippable bundle files."""
    findings: list[str] = []
    try:
        files = bundle_file_list(root)
    except RuntimeError as exc:
        findings.append(str(exc))
        files = list(BUNDLE_FILES)
    for rel in files:
        p = root / rel
        if not p.is_file():
            findings.append(f"missing bundle file: {rel}")
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for label, pat in FORBIDDEN_BUNDLE_PATTERNS:
            for m in pat.finditer(text):
                if rel == "repro.py":
                    line_start = text.rfind("\n", 0, m.start()) + 1
                    line_end = text.find("\n", m.end())
                    line = text[line_start : (len(text) if line_end < 0 else line_end)]
                    if "FORBIDDEN_BUNDLE_PATTERNS" in line or "re.compile(" in line:
                        continue
                findings.append(f"{rel}: matched {label} ({m.group(0)!r})")
    return findings


def make_bundle(out_path: Path, root: Path = SCRIPT_DIR) -> dict[str, Any]:
    """Create a clean, self-contained customer-safe .tar.gz bundle."""
    verified = verify_vendored_runtime(root / "runtime")
    files = bundle_file_list(root)
    findings = scan_bundle_files(root)
    if findings:
        raise RuntimeError("refusing to package bundle; safety scan failed:\n  " + "\n  ".join(findings))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_path, "w:gz") as tf:
        for rel in files:
            src = root / rel
            ti = tf.gettarinfo(str(src), arcname=f"qwen38-repro/{rel}")
            ti.uid = 0
            ti.gid = 0
            ti.uname = "root"
            ti.gname = "root"
            ti.mode = 0o755 if rel in ("repro.sh", "repro.py") else 0o644
            with src.open("rb") as f:
                tf.addfile(ti, f)
    return {
        "ok": True,
        "bundle": str(out_path),
        "sha256": sha256_file(out_path),
        "files": files,
        "vendored_sha256": verified,
    }


def _parse_env_overrides(items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"invalid --env entry (expected KEY=VALUE): {item!r}")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"empty key in --env entry: {item!r}")
        out[k] = v
    return out


_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_ENV_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ROUTER_HOST_RE = re.compile(r"^[A-Za-z0-9._:\[\]-]+$")
_ROUTER_POLICIES = ("prefix", "least-homes", "least-homes-work", "prefix-work", "round-robin", "mode-affinity")


def _is_loopback_host(host: str) -> bool:
    h = host.strip()
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    if h.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _validate_client_api_key_env(raw: Any) -> str:
    if isinstance(raw, bool) or not isinstance(raw, str):
        raise ValueError(f"invalid --client-api-key-env {raw!r}: must be a shell env var name")
    val = raw.strip()
    if val != raw or not _ENV_VAR_NAME_RE.fullmatch(val):
        raise ValueError(
            f"invalid --client-api-key-env {raw!r}: must match ^[A-Za-z_][A-Za-z0-9_]*$"
        )
    return val


def _router_client_api_key_env(router_cfg: dict[str, Any]) -> str:
    raw = router_cfg.get("client_api_key_env")
    return _validate_client_api_key_env("CLIENT_API_KEY" if raw is None else raw)


def _router_client_auth_headers(spec: dict[str, Any]) -> dict[str, str] | None:
    c_env = _router_client_api_key_env(spec.get("router") or {})
    key = (os.environ.get(c_env) or "").strip()
    if not key:
        return None
    return {"Authorization": f"Bearer {key}"}


def _strip_bool_cli_flag(args: list[str], flag: str) -> list[str]:
    return [str(tok) for tok in args if str(tok) != flag]


def _spec_needs_drafter(spec: dict[str, Any]) -> bool:
    return spec.get("engine") == "specpilot" or bool(
        spec.get("drafter_repo") or spec.get("vllm_speculative_config")
    )


def _router_host(router_cfg: dict[str, Any]) -> str:
    return str(router_cfg.get("host") or "127.0.0.1").strip()


def _router_probe_url(router_cfg: dict[str, Any]) -> str:
    host = _router_host(router_cfg)
    if host in ("", "0.0.0.0", "::", "[::]"):
        connect_host = "127.0.0.1"
    elif ":" in host and not host.startswith("["):
        connect_host = f"[{host}]"
    else:
        connect_host = host
    return f"http://{connect_host}:{int(router_cfg['port'])}"


def _strip_cli_flag(args: list[str], flag: str) -> list[str]:
    out: list[str] = []
    i = 0
    prefix = flag + "="
    while i < len(args):
        tok = str(args[i])
        if tok == flag:
            i += 2
            continue
        if tok.startswith(prefix):
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def _extract_last_cli_flag(args: list[Any], flag: str) -> str | None:
    """Return the last value for `--flag val` or `--flag=val` in args, or None."""
    prefix = flag + "="
    found: str | None = None
    i = 0
    while i < len(args):
        tok = str(args[i]).strip()
        if tok == flag:
            if i + 1 < len(args):
                found = str(args[i + 1]).strip()
                i += 2
                continue
        elif tok.startswith(prefix):
            found = tok[len(prefix):].strip()
        i += 1
    return found


def _effective_kv_cache_dtype(spec: dict[str, Any]) -> str:
    """Resolve effective --kv-cache-dtype passed to the engine (matches build_replica_cmd)."""
    explicit = str(spec.get("kv_cache_dtype") or "").strip()
    eff = explicit
    if spec.get("engine") == "specpilot":
        spec_val = _extract_last_cli_flag(spec.get("speculative_extra_args") or [], "--kv-cache-dtype")
        if spec_val is not None:
            eff = spec_val
    if not explicit:
        extra_val = _extract_last_cli_flag(spec.get("extra_engine_args") or [], "--kv-cache-dtype")
        if extra_val is not None:
            eff = extra_val
    return eff.lower()


def _validate_max_open_per_replica(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"router max_open_per_replica must be an integer >= 0, got {raw!r}")
    return raw


def _validate_work_open_weight(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"router work_open_weight must be an integer >= 0, got {raw!r}")
    return raw


def _validate_home_ttl_s(raw: Any) -> float:
    if isinstance(raw, bool):
        raise ValueError(f"router home_ttl_s must be a finite number >= 0, got {raw!r}")
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"router home_ttl_s must be a finite number >= 0, got {raw!r}") from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"router home_ttl_s must be a finite number >= 0, got {raw!r}")
    return val


def _validate_gpu_memory_utilization(raw: Any, *, allow_none: bool) -> float | None:
    if raw is None:
        if allow_none:
            return None
        raise ValueError("--gpu-memory-utilization must be a finite number in (0, 1], got None")
    if isinstance(raw, bool):
        raise ValueError(f"--gpu-memory-utilization must be a finite number in (0, 1], got {raw!r}")
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"--gpu-memory-utilization must be a finite number in (0, 1], got {raw!r}") from exc
    if not math.isfinite(val) or val <= 0.0 or val > 1.0:
        raise ValueError(f"--gpu-memory-utilization must be a finite number in (0, 1], got {raw!r}")
    return val


def _validate_single_spec(
    name: str,
    spec: dict[str, Any],
    *,
    allow_candidate: bool = False,
    allow_greedy_only: bool = False,
    allow_unauthenticated_remote: bool = False,
    specpilot_tree: Path | None = None,
    specpilot_venv: Path | None = None,
    enable_radix: bool = False,
    max_mamba_cache_size_override: int | None = None,
    env_overrides: dict[str, str] | None = None,
) -> None:
    if spec.get("status") == "candidate" and not allow_candidate:
        raise ValueError(
            f"build {name!r} has status='candidate'; pass --allow-candidate to run an unpromoted build"
        )
    if not spec.get("sampling_verified", False) and not allow_greedy_only:
        raise ValueError(
            f"build {name!r} has sampling_verified=false; pass --allow-greedy-only for greedy-only runs"
        )

    image = str(spec.get("image") or "")
    if not DIGEST_RE.match(image):
        raise ValueError(f"image must be pinned by @sha256:<64hex>, got {image!r}")

    rev = str(spec.get("model_revision") or "")
    if not HEX40_RE.match(rev):
        raise ValueError(f"model_revision must be a 40-hex commit SHA, got {rev!r}")

    engine = str(spec.get("engine") or "")
    if engine not in ("vllm", "sglang", "specpilot"):
        raise ValueError(f"unsupported engine {engine!r}")

    copies = int(spec["copies"])
    tp = int(spec["tp"])
    if copies < 1 or tp not in (1, 2, 4, 8):
        raise ValueError(f"invalid copies/tp: {copies}x{tp} (copies must be >= 1 and tp in 1,2,4,8)")

    max_model_len = int(spec["max_model_len"])
    if max_model_len < 128:
        raise ValueError(f"--max-model-len must be >= 128, got {max_model_len}")

    spec["gpu_memory_utilization"] = _validate_gpu_memory_utilization(
        spec.get("gpu_memory_utilization"),
        allow_none=(engine == "vllm"),
    )

    if spec.get("max_total_tokens") is not None:
        if engine not in ("specpilot", "sglang"):
            raise ValueError("--max-total-tokens is only supported with specpilot/sglang builds")
        raw_mt = spec["max_total_tokens"]
        if isinstance(raw_mt, bool):
            raise ValueError(f"--max-total-tokens must be 0 (auto-size) or >= 128, got {raw_mt!r}")
        max_total = int(raw_mt)
        if max_total == 0:
            spec["max_total_tokens"] = None
            for arg_field in ("extra_engine_args", "speculative_extra_args"):
                if spec.get(arg_field):
                    spec[arg_field] = _strip_cli_flag(
                        [str(a) for a in spec[arg_field]],
                        "--max-total-tokens",
                    )
        elif max_total < 128:
            raise ValueError(f"--max-total-tokens must be 0 (auto-size) or >= 128, got {max_total}")
        else:
            spec["max_total_tokens"] = max_total

    if spec.get("language_model_only") is not None:
        raw_lmo = spec["language_model_only"]
        if not isinstance(raw_lmo, bool):
            raise ValueError(f"language_model_only must be a boolean, got {raw_lmo!r}")

    if spec.get("target_overlay") is not None:
        _validate_target_overlay(spec, engine)

    if spec.get("kv_cache_dtype") is not None:
        if engine not in ("specpilot", "sglang"):
            raise ValueError("--kv-cache-dtype is only supported with specpilot/sglang builds")
        kv_dt = str(spec["kv_cache_dtype"]).strip()
        if not kv_dt or not _SAFE_TOKEN_RE.fullmatch(kv_dt):
            raise ValueError(f"invalid --kv-cache-dtype {spec['kv_cache_dtype']!r}")
        spec["kv_cache_dtype"] = kv_dt

    if spec.get("chunked_prefill_size") is not None:
        if engine not in ("specpilot", "sglang"):
            raise ValueError("--chunked-prefill-size is only supported with specpilot/sglang builds")
        raw_cp = spec["chunked_prefill_size"]
        if isinstance(raw_cp, bool):
            raise ValueError(f"--chunked-prefill-size must be an integer >= 128, got {raw_cp!r}")
        cp_val = int(raw_cp)
        if cp_val < 128:
            raise ValueError(f"--chunked-prefill-size must be >= 128, got {cp_val}")
        spec["chunked_prefill_size"] = cp_val

    if spec.get("mamba_radix_cache_strategy") is not None:
        if engine not in ("specpilot", "sglang"):
            raise ValueError("--mamba-radix-cache-strategy is only supported with specpilot/sglang builds")
        strat = str(spec["mamba_radix_cache_strategy"]).strip()
        if not strat or not _SAFE_TOKEN_RE.fullmatch(strat):
            raise ValueError(f"invalid --mamba-radix-cache-strategy {spec['mamba_radix_cache_strategy']!r}")
        spec["mamba_radix_cache_strategy"] = strat

    if spec.get("schedule_policy") is not None:
        if engine not in ("specpilot", "sglang"):
            raise ValueError("--schedule-policy is only supported with specpilot/sglang builds")
        raw_sp = spec["schedule_policy"]
        if isinstance(raw_sp, bool) or not isinstance(raw_sp, str):
            raise ValueError(f"invalid --schedule-policy {raw_sp!r}")
        sp_val = raw_sp.strip()
        if not sp_val or sp_val.startswith("-") or not _SAFE_TOKEN_RE.fullmatch(sp_val):
            raise ValueError(f"invalid --schedule-policy {raw_sp!r}")
        spec["schedule_policy"] = sp_val

    max_num_seqs = int(spec["max_num_seqs"])
    limit = spec.get("max_num_seqs_limit")
    if engine == "vllm" and tp == 1 and limit is not None:
        if not (1 <= max_num_seqs <= int(limit)):
            raise ValueError(
                f"Mamba block limit guard: vLLM TP=1 max_num_seqs={max_num_seqs} outside safe range [1, {limit}] "
                "(Qwen3.8-27B Mamba block limit on H100)"
            )

    engine_env = {str(k): str(v) for k, v in (spec.get("engine_env") or {}).items()}
    if env_overrides:
        engine_env.update(env_overrides)
    spec["engine_env"] = engine_env

    if engine in ("specpilot", "sglang") and "SGLANG_HEALTH_CHECK_TIMEOUT" in engine_env:
        raw_hct = str(engine_env.get("SGLANG_HEALTH_CHECK_TIMEOUT", "")).strip()
        if not re.fullmatch(r"[+-]?[0-9]+", raw_hct):
            raise ValueError(
                f"SGLANG_HEALTH_CHECK_TIMEOUT={raw_hct!r} must be an integer >= 20 "
                "(non-integer values fail SGLang int() parsing at boot)"
            )
        hct_val = int(raw_hct, 10)
        if hct_val < 20:
            raise ValueError(
                f"SGLANG_HEALTH_CHECK_TIMEOUT={raw_hct!r} must be an integer >= 20 "
                "(values < 20s trigger premature /health 503 ejection under heavy prefill)"
            )

    ka_env_var = (
        "VLLM_HTTP_TIMEOUT_KEEP_ALIVE"
        if engine == "vllm"
        else ("SGLANG_TIMEOUT_KEEP_ALIVE" if engine in ("specpilot", "sglang") else None)
    )
    if ka_env_var and ka_env_var in engine_env:
        raw_ka = str(engine_env.get(ka_env_var, "")).strip()
        if not re.fullmatch(r"[+-]?[0-9]+", raw_ka):
            raise ValueError(
                f"{ka_env_var}={raw_ka!r} must be a positive integer >= 1 "
                "(HTTP keep-alive timeout in seconds)"
            )
        ka_val = int(raw_ka, 10)
        if ka_val < 1:
            raise ValueError(
                f"{ka_env_var}={raw_ka!r} must be a positive integer >= 1 "
                "(HTTP keep-alive timeout in seconds)"
            )

    for arg_field in ("extra_engine_args", "speculative_extra_args"):
        for raw_arg in (spec.get(arg_field) or []):
            tok = str(raw_arg).strip()
            if tok == "--timeout-keep-alive" or tok.startswith("--timeout-keep-alive="):
                hint_var = ka_env_var or "VLLM_HTTP_TIMEOUT_KEEP_ALIVE"
                raise ValueError(
                    f"forbidden CLI flag {tok!r} in {arg_field}: HTTP keep-alive is ENV-ONLY "
                    f"({hint_var}=75); passing --timeout-keep-alive fails server argparse at launch"
                )

    if engine == "specpilot":
        drafter_repo = str(spec.get("drafter_repo") or "").strip()
        drafter_rev = str(spec.get("drafter_revision") or "").strip()
        if not drafter_repo:
            raise ValueError(f"specpilot build {name!r} requires drafter_repo")
        if not HEX40_RE.match(drafter_rev):
            raise ValueError(f"drafter_revision must be a 40-hex commit SHA, got {drafter_rev!r}")
        algo = str(spec.get("speculative_algorithm") or "").upper()
        if algo not in ("DFLASH", "DSPARK"):
            raise ValueError(f"unsupported speculative_algorithm {algo!r}; expected DFLASH or DSPARK")
        spec["speculative_algorithm"] = algo

        if spec.get("k001_sample_required", True) and not allow_greedy_only:
            if engine_env.get("SPECPILOT_K001_SAMPLE") != "1":
                raise ValueError(
                    "SpecPilot V1 requires SPECPILOT_K001_SAMPLE=1 in effective engine_env "
                    "(pass --allow-greedy-only only for diagnostic greedy-only runs)"
                )

        eff_kv_dtype = _effective_kv_cache_dtype(spec)
        if (
            eff_kv_dtype.startswith("fp8")
            and engine_env.get("SPECPILOT_D8R3_RBLOCK") == "1"
            and engine_env.get("SPECPILOT_PACKED_FP8_KV", "1") != "1"
        ):
            raise ValueError(
                f"SpecPilot --kv-cache-dtype {eff_kv_dtype} with SPECPILOT_D8R3_RBLOCK=1 requires "
                "SPECPILOT_PACKED_FP8_KV=1 (unset defaults to 1; explicit non-1 crashes at boot)"
            )

        if specpilot_tree is not None:
            resolve_specpilot_tree_layout(specpilot_tree)
        if specpilot_venv is not None:
            validate_specpilot_venv(specpilot_venv)

        if enable_radix:
            spec["enable_radix_cache"] = True
        if max_mamba_cache_size_override is not None:
            spec["max_mamba_cache_size"] = int(max_mamba_cache_size_override)

        max_req = int(spec.get("max_running_requests") or spec["max_num_seqs"])
        spec["max_running_requests"] = max_req
        if spec.get("enable_radix_cache", False):
            mamba_sz = int(spec.get("max_mamba_cache_size") or 0)
            min_mamba = 2 * max_req
            if mamba_sz < min_mamba:
                raise ValueError(
                    f"radix cache guard: max_mamba_cache_size={mamba_sz} must be >= 2 * max_running_requests ({min_mamba})"
                )
    elif engine == "vllm" and (
        spec.get("drafter_repo") or spec.get("drafter_revision") or spec.get("vllm_speculative_config")
    ):
        drafter_repo = str(spec.get("drafter_repo") or "").strip()
        drafter_rev = str(spec.get("drafter_revision") or "").strip()
        if not drafter_repo:
            raise ValueError(f"vllm speculative build {name!r} requires drafter_repo")
        if not HEX40_RE.match(drafter_rev):
            raise ValueError(f"drafter_revision must be a 40-hex commit SHA, got {drafter_rev!r}")
        sc = spec.get("vllm_speculative_config")
        if not isinstance(sc, dict):
            raise ValueError(f"vllm speculative build {name!r} requires dict vllm_speculative_config")
        method = str(sc.get("method") or "").strip()
        if not method:
            raise ValueError(f"vllm_speculative_config in {name!r} requires non-empty method")
        raw_nst = sc.get("num_speculative_tokens")
        if isinstance(raw_nst, bool) or raw_nst is None:
            raise ValueError(
                f"vllm_speculative_config.num_speculative_tokens must be a positive int, got {raw_nst!r}"
            )
        nst = int(raw_nst)
        if nst < 1:
            raise ValueError(f"vllm_speculative_config.num_speculative_tokens must be >= 1, got {nst}")
        sc["method"] = method
        sc["num_speculative_tokens"] = nst

    router_cfg = spec.setdefault("router", {})
    r_host = _router_host(router_cfg)
    if not r_host or not _ROUTER_HOST_RE.fullmatch(r_host):
        raise ValueError(f"invalid router host {router_cfg.get('host')!r}")
    router_cfg["host"] = r_host
    c_env = _router_client_api_key_env(router_cfg)
    router_cfg["client_api_key_env"] = c_env
    if (
        not _is_loopback_host(r_host)
        and not (os.environ.get(c_env) or "").strip()
        and not allow_unauthenticated_remote
    ):
        raise ValueError(
            f"non-loopback --router-host {r_host!r} requires {c_env} to be set "
            f"(export {c_env}=<secret>, or pass --allow-unauthenticated-remote to override)"
        )
    r_policy = str(router_cfg.get("policy") or "")
    if r_policy not in _ROUTER_POLICIES:
        raise ValueError(f"unsupported router policy {r_policy!r}; expected one of {_ROUTER_POLICIES}")
    if router_cfg.get("ready_path") != "/health":
        raise ValueError(
            f"bare engine router must poll ready_path='/health', got {router_cfg.get('ready_path')!r}"
        )
    if router_cfg.get("ready_timeout") is not None:
        raw_rt = router_cfg["ready_timeout"]
        if isinstance(raw_rt, bool):
            raise ValueError(f"router ready_timeout must be > 0, got {raw_rt!r}")
        rt = float(raw_rt)
        if not math.isfinite(rt) or rt <= 0:
            raise ValueError(f"router ready_timeout must be > 0, got {raw_rt!r}")
        router_cfg["ready_timeout"] = rt
    if router_cfg.get("stall_s") is not None:
        raw_st = router_cfg["stall_s"]
        if isinstance(raw_st, bool):
            raise ValueError(f"router stall_s must be a finite number >= 0, got {raw_st!r}")
        st = float(raw_st)
        if not math.isfinite(st) or st < 0.0:
            raise ValueError(f"router stall_s must be a finite number >= 0, got {raw_st!r}")
        router_cfg["stall_s"] = st
    if router_cfg.get("max_open_per_replica") is not None:
        router_cfg["max_open_per_replica"] = _validate_max_open_per_replica(
            router_cfg["max_open_per_replica"]
        )
    if router_cfg.get("home_ttl_s") is not None:
        router_cfg["home_ttl_s"] = _validate_home_ttl_s(router_cfg["home_ttl_s"])
    if router_cfg.get("work_open_weight") is not None:
        router_cfg["work_open_weight"] = _validate_work_open_weight(router_cfg["work_open_weight"])


def load_and_validate_build(
    manifest_path: Path,
    build_name: str | None,
    *,
    allow_candidate: bool = False,
    allow_greedy_only: bool = False,
    copies_override: int | None = None,
    tp_override: int | None = None,
    max_num_seqs_override: int | None = None,
    max_model_len_override: int | None = None,
    gpu_memory_utilization_override: float | None = None,
    max_total_tokens_override: int | None = None,
    language_model_only_override: bool = False,
    kv_cache_dtype_override: str | None = None,
    chunked_prefill_size_override: int | None = None,
    mamba_radix_cache_strategy_override: str | None = None,
    schedule_policy_override: str | None = None,
    port_override: int | None = None,
    base_port_override: int | None = None,
    router_host_override: str | None = None,
    client_api_key_env_override: str | None = None,
    allow_unauthenticated_remote: bool = False,
    router_policy_override: str | None = None,
    stall_s_override: float | None = None,
    router_home_ttl_s_override: float | None = None,
    router_max_open_per_replica_override: int | None = None,
    router_work_open_weight_override: int | None = None,
    specpilot_tree: Path | None = None,
    specpilot_venv: Path | None = None,
    enable_radix: bool = False,
    max_mamba_cache_size_override: int | None = None,
    stock_fallback_replicas: int = 0,
    env_overrides: list[str] | None = None,
    runtime_dir: Path = RUNTIME_DIR,
) -> tuple[str, dict[str, Any]]:
    """Load build definition from manifest and enforce hard safety invariants."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if raw.get("schema") != "qwen38.repro.best_build.v2":
        raise ValueError(f"unsupported manifest schema: {raw.get('schema')!r}")
    builds = raw.get("builds") or {}
    name = build_name or raw.get("default_build")
    if not name or name not in builds:
        raise ValueError(f"unknown build {name!r}; available: {sorted(builds)}")
    spec = copy.deepcopy(builds[name])

    if tp_override is not None:
        tp_val = int(tp_override)
        if tp_val not in (1, 2, 4, 8):
            raise ValueError(f"--tp must be one of 1, 2, 4, 8, got {tp_override}")
        total_gpus = int(spec["copies"]) * int(spec["tp"])
        spec["tp"] = tp_val
        if copies_override is None:
            if total_gpus % tp_val != 0:
                raise ValueError(
                    f"--tp {tp_val} does not evenly divide manifest GPU count {total_gpus}; pass --copies explicitly"
                )
            spec["copies"] = max(1, total_gpus // tp_val)
        spec["layout"] = f"{spec['copies']}x{spec['tp']}"

    if copies_override is not None:
        if copies_override < 1:
            raise ValueError("--copies must be >= 1")
        spec["copies"] = int(copies_override)
        spec["layout"] = f"{spec['copies']}x{spec['tp']}"

    if max_num_seqs_override is not None:
        spec["max_num_seqs"] = int(max_num_seqs_override)
        if spec.get("engine") == "specpilot":
            spec["max_running_requests"] = int(max_num_seqs_override)
            spec["cuda_graph_max_bs_decode"] = int(max_num_seqs_override)

    if max_model_len_override is not None:
        spec["max_model_len"] = int(max_model_len_override)

    if gpu_memory_utilization_override is not None:
        spec["gpu_memory_utilization"] = gpu_memory_utilization_override

    if max_total_tokens_override is not None:
        if isinstance(max_total_tokens_override, bool):
            raise ValueError(
                f"--max-total-tokens must be 0 (auto-size) or >= 128, got {max_total_tokens_override!r}"
            )
        spec["max_total_tokens"] = int(max_total_tokens_override)

    if language_model_only_override:
        spec["language_model_only"] = True

    if kv_cache_dtype_override is not None:
        spec["kv_cache_dtype"] = kv_cache_dtype_override

    if chunked_prefill_size_override is not None:
        spec["chunked_prefill_size"] = chunked_prefill_size_override

    if mamba_radix_cache_strategy_override is not None:
        spec["mamba_radix_cache_strategy"] = mamba_radix_cache_strategy_override

    if schedule_policy_override is not None:
        spec["schedule_policy"] = schedule_policy_override

    if specpilot_venv is not None and spec.get("engine") != "specpilot":
        raise ValueError("--specpilot-venv is only supported with specpilot builds")

    router_cfg = spec.setdefault("router", {})
    if port_override is not None:
        router_cfg["port"] = int(port_override)
    if base_port_override is not None:
        router_cfg["base_port"] = int(base_port_override)
    if router_host_override is not None:
        router_cfg["host"] = router_host_override
    if client_api_key_env_override is not None:
        router_cfg["client_api_key_env"] = client_api_key_env_override
    if router_policy_override is not None:
        router_cfg["policy"] = router_policy_override
    if stall_s_override is not None:
        router_cfg["stall_s"] = stall_s_override
    if router_home_ttl_s_override is not None:
        router_cfg["home_ttl_s"] = router_home_ttl_s_override
    if router_max_open_per_replica_override is not None:
        router_cfg["max_open_per_replica"] = router_max_open_per_replica_override
    if router_work_open_weight_override is not None:
        router_cfg["work_open_weight"] = router_work_open_weight_override

    parsed_env = _parse_env_overrides(env_overrides)
    _validate_single_spec(
        name,
        spec,
        allow_candidate=allow_candidate,
        allow_greedy_only=allow_greedy_only,
        allow_unauthenticated_remote=allow_unauthenticated_remote,
        specpilot_tree=specpilot_tree,
        specpilot_venv=specpilot_venv,
        enable_radix=enable_radix,
        max_mamba_cache_size_override=max_mamba_cache_size_override,
        env_overrides=parsed_env,
    )

    if stock_fallback_replicas < 0:
        raise ValueError("--stock-fallback-replicas must be >= 0")
    if stock_fallback_replicas > 0:
        if spec["engine"] != "specpilot":
            raise ValueError("--stock-fallback-replicas is only supported with specpilot builds")
        if not router_supports_stock_replicas(runtime_dir):
            raise ValueError(
                "--stock-fallback-replicas requires a vendored router with --stock-replicas "
                "split routing (refusing to mix speculative and stock replicas in one router pool)"
            )
        copies = int(spec["copies"])
        if stock_fallback_replicas >= copies:
            raise ValueError(
                f"--stock-fallback-replicas ({stock_fallback_replicas}) must be < total copies ({copies})"
            )
        if "v1-rollback" not in builds:
            raise ValueError("manifest missing v1-rollback build required for --stock-fallback-replicas")
        fb = copy.deepcopy(builds["v1-rollback"])
        fb["tp"] = int(spec["tp"])
        fb["copies"] = stock_fallback_replicas
        fb["layout"] = f"{stock_fallback_replicas}x{fb['tp']}"
        if max_model_len_override is not None:
            fb["max_model_len"] = int(max_model_len_override)
        if language_model_only_override:
            fb["language_model_only"] = True
        _validate_single_spec("v1-rollback", fb, allow_candidate=True, allow_greedy_only=False)
        spec["_fallback_spec"] = fb
    spec["stock_fallback_replicas"] = int(stock_fallback_replicas)
    return name, spec


def compute_boot_waves(copies: int, boot_first_alone: bool, boot_concurrency: int) -> list[list[int]]:
    """Split replica indices into ordered startup waves (GPU 0 alone first when boot_first_alone=True)."""
    if copies <= 0:
        return []
    conc = max(1, int(boot_concurrency or copies))
    if copies == 1:
        return [[0]]
    if boot_first_alone:
        waves = [[0]]
        rest = list(range(1, copies))
        for start in range(0, len(rest), conc):
            waves.append(rest[start : start + conc])
        return waves
    all_idx = list(range(copies))
    return [all_idx[start : start + conc] for start in range(0, len(all_idx), conc)]


def replica_spec_for_index(spec: dict[str, Any], idx: int) -> tuple[str, dict[str, Any]]:
    """Return (role, effective_spec) for replica idx, supporting hybrid stock-fallback replicas."""
    copies = int(spec["copies"])
    fb_n = int(spec.get("stock_fallback_replicas") or 0)
    if fb_n > 0 and idx >= (copies - fb_n):
        return "stock-fallback", spec["_fallback_spec"]
    return ("specpilot" if spec["engine"] == "specpilot" else str(spec["engine"])), spec


def _format_docker_gpus_arg(raw: str) -> str:
    """Quote multi-GPU Docker --gpus device lists for Docker CLI CSV parsing."""
    if raw.startswith('"') and raw.endswith('"'):
        return raw
    if raw.startswith("device=") and "," in raw:
        return f'"{raw}"'
    return raw


def _quote_docker_pin_args(args: list[str]) -> list[str]:
    out = list(args)
    for i in range(len(out) - 1):
        if out[i] == "--gpus":
            out[i + 1] = _format_docker_gpus_arg(str(out[i + 1]))
    return out


def resolve_gpu_selection(
    gpus_spec: str | None,
    *,
    copies: int,
    tp: int,
) -> tuple[str | None, list[int] | None, list[list[int]]]:
    """Validate optional --gpus CSV/cpulist and return (normalized_spec, selected_gpus, gpu_groups)."""
    layout = f"{copies}x{tp}"
    if gpus_spec is None:
        return None, None, pin_plan.parse_groups(layout, None, list(range(copies * tp)))
    norm = gpus_spec.strip()
    if not norm or norm.upper() == "N/A":
        raise ValueError("--gpus must be a non-empty GPU index list/range (e.g. '7', '4,5', '0-3')")
    if any(not part.strip() for part in norm.split(",")):
        raise ValueError(f"--gpus contains an empty element: {gpus_spec!r}")
    selected = pin_plan.parse_cpulist(norm)
    if not selected or any(g < 0 for g in selected):
        raise ValueError(f"--gpus resolved to invalid GPU indices: {gpus_spec!r}")
    groups = pin_plan.parse_groups(layout, None, selected)
    return norm, selected, groups


def _is_hf_hub_snapshot_dir(path: Path) -> bool:
    """Return True if path matches a Hugging Face hub snapshot layout (<repo>/snapshots/<rev>)."""
    if path.parent.name != "snapshots":
        return False
    repo_root = path.parent.parent
    if path.exists():
        return (repo_root / "blobs").is_dir()
    return repo_root.name.startswith("models--")


def _symlink_stays_within(link_path: Path, root: Path) -> bool:
    """Return True iff link_path resolves via relative symlinks that stay within root."""
    root_real = root.resolve()
    cur = link_path
    for _ in range(40):
        if not cur.is_symlink():
            try:
                cur.resolve().relative_to(root_real)
                return True
            except ValueError:
                return False
        raw = os.readlink(cur)
        if os.path.isabs(raw):
            return False
        nxt = Path(os.path.normpath(os.path.join(str(cur.parent), raw)))
        try:
            nxt.relative_to(root_real)
        except ValueError:
            return False
        cur = nxt
    return False


_OVERLAY_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
TARGET_OVERLAY_SRC_MOUNT = "/models/target-src"
TARGET_OVERLAY_INDEX = "model.safetensors.index.json"


def _validate_target_overlay(spec: dict[str, Any], engine: str) -> None:
    """target_overlay = {"files": {name: sha256}}: small files layered over the target snapshot.

    Pins only file names and SHAs (no host paths or URIs) so the bundle stays portable.
    """
    if engine != "specpilot":
        raise ValueError("target_overlay is only supported with specpilot builds")
    ov = spec["target_overlay"]
    if not isinstance(ov, dict) or set(ov) != {"files"}:
        raise ValueError("target_overlay must be an object with exactly one key: files")
    files = ov["files"]
    if not isinstance(files, dict) or not files:
        raise ValueError("target_overlay.files must be a non-empty object of {file name: sha256}")
    for name, sha in files.items():
        if not isinstance(name, str) or not _OVERLAY_FILE_RE.fullmatch(name) or name in (".", ".."):
            raise ValueError(f"invalid target_overlay file name {name!r}")
        if not isinstance(sha, str) or not _HEX64_RE.fullmatch(sha):
            raise ValueError(f"target_overlay sha256 for {name!r} must be 64 lowercase hex chars")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def target_overlay_dir_for(spec: dict[str, Any], workdir: Path) -> Path:
    files = spec["target_overlay"]["files"]
    key = hashlib.sha256(json.dumps(files, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return workdir.resolve() / "weights" / f"target-overlay-{key}"


def _check_overlay_index(base_index: Path, overlay_index: Path, overlay_files: set[str]) -> None:
    base = json.loads(base_index.read_text(encoding="utf-8")).get("weight_map")
    new = json.loads(overlay_index.read_text(encoding="utf-8")).get("weight_map")
    if not isinstance(base, dict) or not isinstance(new, dict):
        raise ValueError("model.safetensors.index.json must carry a weight_map object")
    for k, v in base.items():
        if new.get(k) != v:
            raise ValueError(f"overlay index changes base weight_map entry {k!r} ({v!r} -> {new.get(k)!r})")
    for k in set(new) - set(base):
        if new[k] not in overlay_files or new[k] == TARGET_OVERLAY_INDEX:
            raise ValueError(f"overlay index adds {k!r} -> {new[k]!r}, which is not a pinned overlay file")


def build_target_overlay(
    spec: dict[str, Any],
    weights_host_dir: Path,
    overlay_src: Path,
    workdir: Path,
) -> Path:
    """Materialize workdir/weights/target-overlay-<key>/: pinned files copied in, every other
    top-level snapshot entry symlinked to its container path under /models/target-src.

    Mount the snapshot at /models/target-src:ro and this dir at /models/target:ro.
    """
    files: dict[str, str] = spec["target_overlay"]["files"]
    overlay_src = overlay_src.resolve()
    snap = weights_host_dir.resolve() if weights_host_dir.exists() else weights_host_dir
    if not snap.is_dir():
        raise ValueError(f"target snapshot dir not found: {weights_host_dir}")
    for name, want in files.items():
        f = overlay_src / name
        if not f.is_file():
            raise ValueError(f"--target-overlay-dir is missing pinned file {name}")
        got = _sha256_file(f)
        if got != want:
            raise ValueError(f"target_overlay sha256 mismatch for {name}: got {got}, want {want}")
    if TARGET_OVERLAY_INDEX in files:
        base_idx = snap / TARGET_OVERLAY_INDEX
        if not base_idx.exists():
            raise ValueError(f"overlay pins {TARGET_OVERLAY_INDEX} but the target snapshot has none")
        _check_overlay_index(base_idx, overlay_src / TARGET_OVERLAY_INDEX, set(files))
    _, src_model_path = _resolve_container_model_mount(snap, TARGET_OVERLAY_SRC_MOUNT)
    out = target_overlay_dir_for(spec, workdir)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{out.name}.{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        tmp.mkdir()
        for entry in sorted(snap.iterdir()):
            if entry.name in files:
                continue
            os.symlink(f"{src_model_path}/{entry.name}", tmp / entry.name)
        for name in sorted(files):
            dst = tmp / name
            shutil.copyfile(overlay_src / name, dst)
            os.chmod(dst, 0o444)
            if _sha256_file(dst) != files[name]:
                raise ValueError(f"target_overlay copy of {name} changed sha256")
        if out.exists():
            shutil.rmtree(out)
        tmp.rename(out)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out


def _resolve_container_model_mount(host_dir: Path, mount_base: str) -> tuple[Path, str]:
    """Return (host_mount_path, container_model_path) for Docker bind-mounting a model dir.

    For Hugging Face hub snapshot layouts (<repo>/snapshots/<rev> with sibling <repo>/blobs),
    bind-mount <repo> at mount_base so relative ../../blobs/* symlinks resolve inside Docker,
    and pass <mount_base>/snapshots/<rev> to the serving engine.
    """
    target = host_dir.resolve() if host_dir.exists() else host_dir
    if _is_hf_hub_snapshot_dir(target):
        return target.parent.parent, f"{mount_base}/snapshots/{target.name}"
    return target, mount_base


def _copy_hardlink_tree(
    src_root: Path,
    cur_src: Path,
    cur_dst: Path,
    visited_dirs: frozenset[tuple[int, int]],
) -> None:
    st = os.stat(cur_src)
    dir_key = (st.st_dev, st.st_ino)
    if dir_key in visited_dirs:
        raise RuntimeError(f"symlink directory cycle in {src_root} at {cur_src}")
    next_visited = visited_dirs | {dir_key}
    cur_dst.mkdir(parents=True, exist_ok=True)
    for entry in sorted(cur_src.iterdir()):
        if entry.is_symlink() and not entry.exists():
            raise RuntimeError(f"dangling symlink in {src_root}: {entry.name} -> {os.readlink(entry)}")
        resolved = entry.resolve()
        dst = cur_dst / entry.name
        if resolved.is_dir():
            _copy_hardlink_tree(src_root, resolved, dst, next_visited)
        elif resolved.is_file():
            try:
                os.link(resolved, dst)
            except OSError as exc:
                raise RuntimeError(
                    f"cannot hardlink {entry} -> {resolved} into {dst} ({exc}); "
                    "keep --workdir on the same filesystem with linkable permissions, "
                    "use a Hugging Face hub snapshot layout (models--*/snapshots/<rev> with ../blobs), "
                    "or pass a self-contained directory"
                ) from exc


def _flat_view(label: str, src_real: Path, workdir: Path) -> Path:
    """Materialize a self-contained hardlinked view under workdir/weights/ for escaping symlinks."""
    key = hashlib.sha256(str(src_real).encode("utf-8")).hexdigest()[:12]
    weights_root = workdir.resolve() / "weights"
    weights_root.mkdir(parents=True, exist_ok=True)
    flat_dir = weights_root / f"{label}-flat-{key}"
    tmp_dir = weights_root / f".{label}-flat-{key}.{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    try:
        _copy_hardlink_tree(src_real, src_real, tmp_dir, frozenset())
        if flat_dir.exists():
            shutil.rmtree(flat_dir)
        tmp_dir.rename(flat_dir)
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return flat_dir


def _prepare_model_dir(label: str, src: Path, workdir: Path) -> Path:
    """Validate symlinks in a model directory so files resolve inside Docker bind mounts.

    - Dangling symlinks (or symlink loops) fail fast before launching Docker.
    - Plain directories and directories with only internal relative symlinks are used as-is.
    - Hugging Face hub snapshots (<repo>/snapshots/<rev> with sibling blobs/) whose escaping
      symlinks are relative and remain within <repo> are used as-is (mounted at <repo> in Docker,
      requiring zero hardlinks and working across filesystems or fs.protected_hardlinks).
    - Any other escaping or absolute symlinks fall back to a hardlinked flat view under workdir.
    """
    src_real = src.resolve()
    escaping_links: list[Path] = []
    for root, dirnames, filenames in os.walk(src_real, followlinks=False):
        root_p = Path(root)
        for name in [*dirnames, *filenames]:
            p = root_p / name
            if not p.is_symlink():
                continue
            if not os.path.exists(p):
                raise RuntimeError(
                    f"dangling symlink in {label} directory {src}: {p.relative_to(src_real)} -> {os.readlink(p)}"
                )
            if not _symlink_stays_within(p, src_real):
                escaping_links.append(p)
    if not escaping_links:
        return src_real
    if _is_hf_hub_snapshot_dir(src_real):
        repo_root = src_real.parent.parent
        if all(_symlink_stays_within(p, repo_root) for p in escaping_links):
            return src_real
    return _flat_view(label, src_real, workdir)


SGLANG_NCCL_PORT_OFFSET = 500
SGLANG_NCCL_PORT_STRIDE = 10


def _uses_sglang_nccl(spec: dict[str, Any]) -> bool:
    return str(spec.get("engine") or "") in ("specpilot", "sglang")


def _server_slot_index(server_plan: dict[str, Any], replica_idx: int) -> int:
    gpus = server_plan.get("gpus")
    if isinstance(gpus, (list, tuple)) and gpus:
        return int(gpus[0])
    return int(replica_idx)


def replica_nccl_port(base_port: int, slot_idx: int) -> int:
    """Return a distinct SGLang/SpecPilot --nccl-port spaced away from HTTP ports."""
    if int(slot_idx) < 0:
        raise ValueError(f"slot_idx must be >= 0, got {slot_idx}")
    port = int(base_port) + SGLANG_NCCL_PORT_OFFSET + SGLANG_NCCL_PORT_STRIDE * int(slot_idx)
    if port < 1 or port + 1 > 65535:
        raise ValueError(
            f"computed --nccl-port {port} (needs {port} and {port + 1}) out of valid TCP range 1..65535"
        )
    return port


def compute_replica_nccl_ports(spec: dict[str, Any], plan: dict[str, Any]) -> list[int | None]:
    """Compute per-replica --nccl-port values (None for non-SGLang replicas)."""
    base_port = int(spec["router"]["base_port"])
    out: list[int | None] = []
    for i, srv in enumerate(plan["servers"]):
        _, rep_spec = replica_spec_for_index(spec, i)
        if _uses_sglang_nccl(rep_spec):
            out.append(replica_nccl_port(base_port, _server_slot_index(srv, i)))
        else:
            out.append(None)
    return out


def validate_fleet_ports(
    router_port: int,
    replica_ports: list[int],
    nccl_ports: list[int | None] | None = None,
) -> list[int]:
    """Validate router, replica, and SGLang/SpecPilot NCCL port pairs (nccl, nccl+1).

    Refuses out-of-range ports, duplicate HTTP ports, router/replica/NCCL collisions,
    and NCCL ports spaced closer than SGLANG_NCCL_PORT_STRIDE (10) to another NCCL port
    or any HTTP port. Returns the ordered list of TCP ports to pre-check free before boot.
    """
    r_port = int(router_port)
    if r_port < 1 or r_port > 65535:
        raise ValueError(f"router_port out of valid TCP range 1..65535: {r_port}")

    http_ports: list[int] = [r_port]
    seen_http: set[int] = {r_port}
    for rp in replica_ports:
        p = int(rp)
        if p < 1 or p > 65535:
            raise ValueError(f"replica port out of valid TCP range 1..65535: {p}")
        if p in seen_http:
            raise ValueError(f"duplicate or colliding HTTP port {p} across router/replicas")
        seen_http.add(p)
        http_ports.append(p)

    active_nccl: list[int] = []
    for raw_np in nccl_ports or []:
        if raw_np is None:
            continue
        np = int(raw_np)
        if np < 1 or np + 1 > 65535:
            raise ValueError(
                f"--nccl-port {np} (needs {np} and {np + 1}) out of valid TCP range 1..65535"
            )
        for hp in http_ports:
            if np == hp or np + 1 == hp:
                raise ValueError(f"--nccl-port pair ({np}, {np + 1}) collides with HTTP port {hp}")
            if min(abs(np - hp), abs((np + 1) - hp)) < SGLANG_NCCL_PORT_STRIDE:
                raise ValueError(
                    f"--nccl-port {np} too close to HTTP port {hp} "
                    f"(need spacing >= {SGLANG_NCCL_PORT_STRIDE})"
                )
        for prev in active_nccl:
            if abs(np - prev) < SGLANG_NCCL_PORT_STRIDE:
                raise ValueError(
                    f"--nccl-port {np} too close to --nccl-port {prev} "
                    f"(need spacing >= {SGLANG_NCCL_PORT_STRIDE})"
                )
        active_nccl.append(np)

    required_ports = list(http_ports)
    for np in active_nccl:
        required_ports.extend((np, np + 1))
    return required_ports


def build_engine_container_cmd(
    spec: dict[str, Any],
    server_plan: dict[str, Any],
    *,
    replica_idx: int,
    container_name: str,
    weights_host_dir: Path,
    drafter_host_dir: Path | None = None,
    cache_root: Path | None = None,
    specpilot_tree: Path | None = None,
    specpilot_venv: Path | None = None,
    use_pin: bool = True,
    allow_greedy_only: bool = False,
    nccl_port: int | None = None,
    target_overlay_dir: Path | None = None,
) -> list[str]:
    """Construct the exact `docker run` argv for one serving replica."""
    engine = spec["engine"]
    entrypoint = list(
        spec.get("entrypoint")
        or (["vllm"] if engine == "vllm" else ["python3", "-m", "sglang.launch_server"])
    )
    cmd = [
        "docker",
        "run",
        "--rm",
        "--name",
        container_name,
        "--network",
        "host",
        "--ipc",
        "host",
        "--shm-size",
        "16g",
    ]
    if use_pin:
        cmd.extend(_quote_docker_pin_args(list(server_plan["docker_pin_args"])))
    else:
        gpu_csv = str(server_plan["cuda_visible_devices"])
        cmd.extend(["--gpus", _format_docker_gpus_arg(f"device={gpu_csv}")])

    env_map: dict[str, str] = {}
    if use_pin:
        env_map.update({k: str(v) for k, v in server_plan["docker_env"].items()})
    env_map.update(
        {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
        }
    )
    for k, v in (spec.get("engine_env") or {}).items():
        env_map[str(k)] = str(v)
    if engine == "vllm":
        env_map.setdefault("VLLM_USAGE_STATS_DISABLED", "1")
        env_map.setdefault("VLLM_HTTP_TIMEOUT_KEEP_ALIVE", "75")
    elif engine in ("specpilot", "sglang"):
        env_map.setdefault("SGLANG_TIMEOUT_KEEP_ALIVE", "75")

    if engine == "specpilot" and spec.get("k001_sample_required", True) and not allow_greedy_only:
        if env_map.get("SPECPILOT_K001_SAMPLE") != "1":
            raise AssertionError("SPECPILOT_K001_SAMPLE=1 must be set in SpecPilot container env")

    mounts: list[str] = []
    target_model_path = "/models/target"
    drafter_model_path = "/models/drafter"
    current_model_path = "/models/current"
    if engine == "specpilot":
        if drafter_host_dir is None:
            raise ValueError("specpilot build requires drafter_host_dir")
        if bool(spec.get("target_overlay")) != (target_overlay_dir is not None):
            raise ValueError("target_overlay builds need target_overlay_dir, and only they may pass it")
        if target_overlay_dir is not None:
            src_mount, _ = _resolve_container_model_mount(weights_host_dir, TARGET_OVERLAY_SRC_MOUNT)
            mounts.append(f"{src_mount}:{TARGET_OVERLAY_SRC_MOUNT}:ro")
            target_mount_src, target_model_path = target_overlay_dir, "/models/target"
        else:
            target_mount_src, target_model_path = _resolve_container_model_mount(weights_host_dir, "/models/target")
        drafter_mount_src, drafter_model_path = _resolve_container_model_mount(drafter_host_dir, "/models/drafter")
        mounts.append(f"{target_mount_src}:/models/target:ro")
        mounts.append(f"{drafter_mount_src}:/models/drafter:ro")
        if specpilot_tree is not None:
            mounts.append(f"{specpilot_tree.resolve()}:/opt/specpilot:ro")
            sp_pypath = resolve_specpilot_tree_layout(specpilot_tree)
            existing_pypath = env_map.get("PYTHONPATH", "").strip()
            env_map["PYTHONPATH"] = f"{sp_pypath}:{existing_pypath}" if existing_pypath else sp_pypath
        if specpilot_venv is not None:
            venv_root = validate_specpilot_venv(specpilot_venv)
            mounts.append(f"{venv_root}:/opt/specpilot-venv:ro")
            entrypoint = ["/opt/specpilot-venv/venv/bin/python", "-m", "sglang.launch_server"]
            env_map.setdefault("VIRTUAL_ENV", "/opt/specpilot-venv/venv")
            env_map.setdefault("CUDA_HOME", "/usr/local/cuda")
            env_map.setdefault("PYTHONNOUSERSITE", "1")
            env_map.setdefault(
                "PATH",
                "/opt/specpilot-venv/venv/bin:"
                "/opt/specpilot-venv/venv/lib/python3.11/site-packages/nvidia/cu13/bin:"
                "/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
            )
            env_map.setdefault(
                "LD_LIBRARY_PATH",
                "/opt/specpilot-venv/venv/lib/python3.11/site-packages/nvidia/cu13/lib:"
                "/opt/specpilot-venv/venv/lib/python3.11/site-packages/torch/lib:"
                "/opt/specpilot-venv/venv/lib/python3.11/site-packages/nvidia/cublas/lib:"
                "/opt/specpilot-venv/venv/lib/python3.11/site-packages/nvidia/cudnn/lib",
            )
        if cache_root is not None:
            gpu_jit = cache_root / f"gpu{replica_idx}" / "sglang" / "jit"
            gpu_cache = cache_root / f"gpu{replica_idx}" / "sglang" / "cache"
            gpu_ext = cache_root / f"gpu{replica_idx}" / "torch_extensions"
            shared = cache_root / "shared"
            mounts.extend(
                [
                    f"{gpu_jit}:/cache/sglang/jit",
                    f"{gpu_cache}:/cache/sglang/cache",
                    f"{gpu_ext}:/cache/torch_extensions",
                    f"{shared / 'triton'}:/cache/triton",
                    f"{shared / 'inductor'}:/cache/inductor",
                    f"{shared / 'deep_gemm'}:/cache/deep_gemm",
                    f"{shared / 'nv'}:/cache/nv",
                ]
            )
            env_map.setdefault("SGLANG_JIT_CACHE_DIR", "/cache/sglang/jit")
            env_map.setdefault("SGLANG_CACHE_DIR", "/cache/sglang/cache")
            env_map.setdefault("TORCH_EXTENSIONS_DIR", "/cache/torch_extensions")
            env_map.setdefault("TRITON_CACHE_DIR", "/cache/triton")
            env_map.setdefault("TORCHINDUCTOR_CACHE_DIR", "/cache/inductor")
            env_map.setdefault("SGLANG_DG_CACHE_DIR", "/cache/deep_gemm")
            env_map.setdefault("CUDA_CACHE_PATH", "/cache/nv")
    else:
        current_mount_src, current_model_path = _resolve_container_model_mount(weights_host_dir, "/models/current")
        mounts.append(f"{current_mount_src}:/models/current:ro")
        if engine == "vllm" and _spec_needs_drafter(spec):
            if drafter_host_dir is None:
                raise ValueError("vllm speculative build requires drafter_host_dir")
            drafter_mount_src, drafter_model_path = _resolve_container_model_mount(
                drafter_host_dir, "/models/drafter"
            )
            mounts.append(f"{drafter_mount_src}:/models/drafter:ro")

    # Hard safety invariant: never pass CUDA_VISIBLE_DEVICES inside docker --gpus device=<i>.
    if "CUDA_VISIBLE_DEVICES" in env_map:
        raise AssertionError("CUDA_VISIBLE_DEVICES must never be passed into docker --gpus containers")
    for k, v in sorted(env_map.items()):
        cmd.extend(["-e", f"{k}={v}"])
    for m in mounts:
        cmd.extend(["-v", m])

    cmd.extend(["--entrypoint", entrypoint[0], spec["image"]])
    cmd.extend(entrypoint[1:])

    port = str(server_plan["port"])
    resolved_nccl_port: int | None = None
    if _uses_sglang_nccl(spec):
        if nccl_port is not None:
            resolved_nccl_port = int(nccl_port)
            if resolved_nccl_port < 1 or resolved_nccl_port + 1 > 65535:
                raise ValueError(
                    f"--nccl-port {resolved_nccl_port} (needs {resolved_nccl_port} and "
                    f"{resolved_nccl_port + 1}) out of valid TCP range 1..65535"
                )
        else:
            r_base = (spec.get("router") or {}).get("base_port")
            base_for_nccl = int(r_base) if r_base is not None else int(server_plan["port"])
            resolved_nccl_port = replica_nccl_port(base_for_nccl, _server_slot_index(server_plan, replica_idx))
    if engine == "vllm":
        cmd.extend(
            [
                "serve",
                current_model_path,
                "--served-model-name",
                str(spec["served_model_name"]),
                "--host",
                "127.0.0.1",
                "--port",
                port,
                "--tensor-parallel-size",
                str(spec["tp"]),
                "--max-num-seqs",
                str(spec["max_num_seqs"]),
                "--max-model-len",
                str(spec["max_model_len"]),
            ]
        )
        if spec.get("gpu_memory_utilization") is not None:
            cmd.extend(["--gpu-memory-utilization", str(spec["gpu_memory_utilization"])])
        if spec.get("enable_prefix_caching", True):
            cmd.append("--enable-prefix-caching")
        if spec.get("language_model_only"):
            cmd.append("--language-model-only")
        if spec.get("trust_remote_code", True):
            cmd.append("--trust-remote-code")
        if _spec_needs_drafter(spec):
            sc = dict(spec["vllm_speculative_config"])
            sc.pop("revision", None)
            sc["model"] = drafter_model_path
            cmd.extend(["--speculative-config", json.dumps(sc, separators=(",", ":"), sort_keys=True)])
    elif engine == "specpilot":
        max_req = int(spec.get("max_running_requests") or spec["max_num_seqs"])
        cg_bs = int(spec.get("cuda_graph_max_bs_decode") or max_req)
        cmd.extend(
            [
                "--model-path",
                target_model_path,
                "--served-model-name",
                str(spec["served_model_name"]),
                "--host",
                "127.0.0.1",
                "--port",
                port,
                "--nccl-port",
                str(resolved_nccl_port),
                "--tp-size",
                str(spec["tp"]),
                "--context-length",
                str(spec["max_model_len"]),
                "--chunked-prefill-size",
                str(spec.get("chunked_prefill_size") or 8192),
                "--mem-fraction-static",
                str(spec["gpu_memory_utilization"]),
                "--max-running-requests",
                str(max_req),
                "--cuda-graph-max-bs-decode",
                str(cg_bs),
                "--speculative-algorithm",
                str(spec["speculative_algorithm"]),
                "--speculative-draft-model-path",
                drafter_model_path,
                "--speculative-num-draft-tokens",
                str(spec.get("speculative_num_draft_tokens") or 16),
            ]
        )
        if spec.get("max_total_tokens"):
            cmd.extend(["--max-total-tokens", str(spec["max_total_tokens"])])
        if spec.get("kv_cache_dtype"):
            cmd.extend(["--kv-cache-dtype", str(spec["kv_cache_dtype"])])
        spec_extra = [str(a) for a in (spec.get("speculative_extra_args") or [])]
        if spec.get("max_total_tokens"):
            spec_extra = _strip_cli_flag(spec_extra, "--max-total-tokens")
        if spec.get("schedule_policy"):
            spec_extra = _strip_cli_flag(spec_extra, "--schedule-policy")
        if spec.get("language_model_only"):
            spec_extra = _strip_bool_cli_flag(spec_extra, "--language-model-only")
        cmd.extend(spec_extra)
        if spec.get("schedule_policy"):
            cmd.extend(["--schedule-policy", str(spec["schedule_policy"])])
        if spec.get("enable_radix_cache", False):
            cmd.extend(["--max-mamba-cache-size", str(spec["max_mamba_cache_size"])])
        else:
            cmd.append("--disable-radix-cache")
        if spec.get("mamba_radix_cache_strategy"):
            cmd.extend(["--mamba-radix-cache-strategy", str(spec["mamba_radix_cache_strategy"])])
        if spec.get("language_model_only"):
            cmd.append("--language-model-only")
        if spec.get("trust_remote_code", True):
            cmd.append("--trust-remote-code")
    else:
        cmd.extend(
            [
                "--model-path",
                current_model_path,
                "--served-model-name",
                str(spec["served_model_name"]),
                "--host",
                "127.0.0.1",
                "--port",
                port,
                "--nccl-port",
                str(resolved_nccl_port),
                "--tp-size",
                str(spec["tp"]),
                "--context-length",
                str(spec["max_model_len"]),
                "--mem-fraction-static",
                str(spec["gpu_memory_utilization"]),
            ]
        )
        if spec.get("chunked_prefill_size") is not None:
            cmd.extend(["--chunked-prefill-size", str(spec["chunked_prefill_size"])])
        if spec.get("max_total_tokens"):
            cmd.extend(["--max-total-tokens", str(spec["max_total_tokens"])])
        if spec.get("kv_cache_dtype"):
            cmd.extend(["--kv-cache-dtype", str(spec["kv_cache_dtype"])])
        if spec.get("mamba_radix_cache_strategy"):
            cmd.extend(["--mamba-radix-cache-strategy", str(spec["mamba_radix_cache_strategy"])])
        if spec.get("schedule_policy"):
            cmd.extend(["--schedule-policy", str(spec["schedule_policy"])])
        if spec.get("language_model_only"):
            cmd.append("--language-model-only")
        if spec.get("trust_remote_code", True):
            cmd.append("--trust-remote-code")

    extra_args = [str(a) for a in (spec.get("extra_engine_args") or [])]
    if engine == "vllm" and spec.get("gpu_memory_utilization") is not None:
        extra_args = _strip_cli_flag(extra_args, "--gpu-memory-utilization")
    if spec.get("max_total_tokens"):
        extra_args = _strip_cli_flag(extra_args, "--max-total-tokens")
    if spec.get("kv_cache_dtype"):
        extra_args = _strip_cli_flag(extra_args, "--kv-cache-dtype")
    if spec.get("mamba_radix_cache_strategy"):
        extra_args = _strip_cli_flag(extra_args, "--mamba-radix-cache-strategy")
    if spec.get("schedule_policy"):
        extra_args = _strip_cli_flag(extra_args, "--schedule-policy")
    if spec.get("language_model_only"):
        extra_args = _strip_bool_cli_flag(extra_args, "--language-model-only")
    if engine == "specpilot" or (engine == "sglang" and spec.get("chunked_prefill_size") is not None):
        extra_args = _strip_cli_flag(extra_args, "--chunked-prefill-size")
    if _uses_sglang_nccl(spec):
        extra_args = _strip_cli_flag(extra_args, "--nccl-port")
    cmd.extend(extra_args)
    return cmd


def build_router_cmd(
    spec: dict[str, Any],
    replica_urls: list[str],
    *,
    runtime_dir: Path = RUNTIME_DIR,
    router_plan: dict[str, Any] | None = None,
    use_numactl: bool = False,
) -> list[str]:
    """Construct the command to run the vendored sticky router under `python3 -I`."""
    rc = spec["router"]
    prefix: list[str] = []
    if use_numactl and router_plan and shutil.which("numactl"):
        prefix = list(router_plan["numactl_prefix"])
    bootstrap = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import router; raise SystemExit(router.main(sys.argv[2:]))"
    )
    fb_n = int(spec.get("stock_fallback_replicas") or 0)
    router_args: list[str] = []
    if fb_n > 0:
        if not router_supports_stock_replicas(runtime_dir):
            raise ValueError(
                "--stock-fallback-replicas requires a vendored router with --stock-replicas "
                "split routing"
            )
        if fb_n >= len(replica_urls):
            raise ValueError(
                f"stock_fallback_replicas ({fb_n}) must be < len(replica_urls) ({len(replica_urls)})"
            )
        primary_urls = replica_urls[:-fb_n]
        stock_urls = replica_urls[-fb_n:]
        router_args.extend(["--replicas", ",".join(primary_urls), "--stock-replicas", ",".join(stock_urls)])
    else:
        router_args.extend(["--replicas", ",".join(replica_urls)])

    extra_router_args: list[str] = []
    if rc.get("ready_timeout") is not None:
        rt = rc["ready_timeout"]
        rt_str = str(int(rt)) if isinstance(rt, (int, float)) and float(rt).is_integer() else str(rt)
        extra_router_args.extend(["--ready-timeout", rt_str])
    if rc.get("stall_s") is not None:
        st = float(rc["stall_s"])
        if st > 0.0:
            st_str = str(int(st)) if st.is_integer() else str(st)
            extra_router_args.extend(["--stall-s", st_str])
    if rc.get("home_ttl_s") is not None:
        ht = _validate_home_ttl_s(rc["home_ttl_s"])
        ht_str = str(int(ht)) if ht.is_integer() else str(ht)
        extra_router_args.extend(["--home-ttl-s", ht_str])
    if rc.get("max_open_per_replica") is not None:
        mo = _validate_max_open_per_replica(rc["max_open_per_replica"])
        if mo > 0:
            extra_router_args.extend(["--max-open-per-replica", str(mo)])
    if rc.get("work_open_weight") is not None:
        wow = _validate_work_open_weight(rc["work_open_weight"])
        extra_router_args.extend(["--work-open-weight", str(wow)])
    extra_router_args.extend(["--client-api-key-env", _router_client_api_key_env(rc)])

    return prefix + [
        sys.executable,
        "-I",
        "-B",
        "-c",
        bootstrap,
        str(runtime_dir),
        *router_args,
        "--host",
        _router_host(rc),
        "--port",
        str(rc["port"]),
        "--policy",
        str(rc["policy"]),
        "--balance",
        str(rc["balance"]),
        "--block-chars",
        str(rc["block_chars"]),
        "--min-match-blocks",
        str(rc["min_match_blocks"]),
        "--ready-path",
        str(rc["ready_path"]),
        "--ready-min",
        str(rc["ready_min"]),
        *extra_router_args,
    ]


def check_port_free(port: int, host: str = "0.0.0.0") -> bool:
    hosts = (host, "127.0.0.1") if host == "0.0.0.0" else (host,)
    for bind_host in hosts:
        clean_host = bind_host.strip("[]")
        family = socket.AF_INET6 if ":" in clean_host else socket.AF_INET
        with socket.socket(family, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((clean_host, port))
            except OSError:
                return False
    return True


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        stat = stat_path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return not Path("/proc").is_dir()
    except OSError:
        return True
    rparen = stat.rfind(")")
    if rparen != -1:
        fields = stat[rparen + 1 :].split()
        if fields and fields[0] in ("Z", "X", "x"):
            return False
    return True


def write_fleet_state(
    workdir: Path,
    *,
    build_name: str,
    mode: str,
    router_pid: int | None,
    containers: list[str],
    ports: list[int],
) -> Path:
    state_path = workdir / "fleet_state.json"
    doc = {
        "schema": "qwen38.repro.fleet_state.v1",
        "timestamp_utc": utc_now_iso(),
        "build": build_name,
        "mode": mode,
        "harness_pid": os.getpid(),
        "router_pid": router_pid,
        "containers": list(containers),
        "ports": [int(p) for p in ports],
    }
    tmp = workdir / f".fleet_state.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, state_path)
    return state_path


def clear_fleet_state(workdir: Path) -> None:
    state_path = workdir / "fleet_state.json"
    try:
        if state_path.is_file():
            data = json.loads(state_path.read_text(encoding="utf-8"))
            if data.get("harness_pid") == os.getpid():
                state_path.unlink()
    except OSError:
        pass


def stop_recorded_fleet(workdir: Path, *, timeout_s: float = 15.0) -> dict[str, Any]:
    """Stop a prior fleet recorded in <workdir>/fleet_state.json and wait for its ports to free."""
    state_path = workdir / "fleet_state.json"
    if not state_path.is_file():
        return {"ok": True, "found": False, "stopped": False}
    state = json.loads(state_path.read_text(encoding="utf-8"))
    containers = [str(c) for c in (state.get("containers") or [])]
    ports = [int(p) for p in (state.get("ports") or [])]
    harness_pid = int(state.get("harness_pid") or 0)
    router_pid = int(state.get("router_pid") or 0)
    my_pid = os.getpid()

    for cname in containers:
        if shutil.which("docker"):
            subprocess.run(["docker", "rm", "-f", cname], capture_output=True, check=False)

    pids_to_stop = [p for p in (harness_pid, router_pid) if p > 0 and p != my_pid]
    for pid in pids_to_stop:
        if _pid_alive(pid):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass

    deadline = time.monotonic() + timeout_s
    half = time.monotonic() + (timeout_s / 2.0)
    sent_kill = False
    while time.monotonic() < deadline:
        alive = [p for p in pids_to_stop if _pid_alive(p)]
        busy = [p for p in ports if not check_port_free(p)]
        if not alive and not busy:
            break
        if not sent_kill and time.monotonic() >= half:
            for pid in alive:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            sent_kill = True
        time.sleep(0.1)

    still_busy = [p for p in ports if not check_port_free(p)]
    try:
        state_path.unlink()
    except OSError:
        pass
    if still_busy:
        raise RuntimeError(f"stopped prior fleet, but ports remained busy: {still_busy}")
    return {
        "ok": True,
        "found": True,
        "stopped": True,
        "previous_build": state.get("build"),
        "ports_freed": ports,
        "containers_removed": containers,
    }


def preflight_live(spec: dict[str, Any], workdir: Path, source: str, ports: list[int]) -> dict[str, Any]:
    """Verify host prerequisites before touching Docker or downloading weights."""
    info: dict[str, Any] = {}
    if not shutil.which("docker"):
        raise RuntimeError("docker CLI not found in PATH")
    r_dock = subprocess.run(
        ["docker", "info", "--format", "{{.ServerVersion}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if r_dock.returncode != 0:
        raise RuntimeError(f"docker daemon unreachable: {r_dock.stderr.strip()}")
    info["docker_version"] = r_dock.stdout.strip()

    if not shutil.which("nvidia-smi"):
        raise RuntimeError("nvidia-smi not found in PATH")
    r_gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    if r_gpu.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {r_gpu.stderr.strip()}")
    gpu_lines = [ln.strip() for ln in r_gpu.stdout.splitlines() if ln.strip()]
    need_gpus = int(spec["copies"]) * int(spec["tp"])
    if len(gpu_lines) < need_gpus:
        raise RuntimeError(f"need {need_gpus} GPUs for layout {spec['layout']}, found {len(gpu_lines)}")
    info["gpus_detected"] = len(gpu_lines)

    workdir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(workdir).free / (1024 ** 3)
    info["free_gb"] = round(free_gb, 1)
    min_gb = float(spec.get("min_free_gb") or 80)
    if source != "local" and free_gb < min_gb:
        raise RuntimeError(f"insufficient free disk under {workdir}: {free_gb:.1f} GB < {min_gb:.1f} GB")

    r_cfg = spec.get("router") or {}
    r_port = int(r_cfg["port"]) if r_cfg.get("port") is not None else -1
    r_host = _router_host(r_cfg) if r_cfg else "0.0.0.0"
    busy = [
        p
        for p in ports
        if not check_port_free(p, host=(r_host if p == r_port else "0.0.0.0"))
    ]
    if busy:
        raise RuntimeError(f"required TCP ports already in use: {busy} (pass --replace-running to replace a live fleet)")
    info["ports_checked"] = ports
    return info


def ensure_docker_image(image: str) -> None:
    r = subprocess.run(["docker", "image", "inspect", image], capture_output=True, text=True, check=False)
    if r.returncode == 0:
        return
    print(f"[repro] pulling pinned image {image} ...", file=sys.stderr, flush=True)
    subprocess.run(["docker", "pull", image], check=True)


def _safe_extract_tar(archive_path: Path, dest_dir: Path) -> None:
    """Safely extract a tar/tar.gz archive into dest_dir without path traversal."""
    dest_real = dest_dir.resolve()
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                raise RuntimeError(f"refusing archive symlink entry: {member.name}")
            target = (dest_real / member.name).resolve()
            if os.path.commonpath([str(dest_real), str(target)]) != str(dest_real):
                raise RuntimeError(f"refusing archive path traversal entry: {member.name}")
        if sys.version_info >= (3, 12):
            tf.extractall(dest_real, filter="data")
        else:
            tf.extractall(dest_real)


def _stage_one_repo(
    *,
    label: str,
    repo: str,
    rev: str,
    image: str,
    source: str,
    workdir: Path,
    local_dir: Path | None,
    http_url: str | None,
) -> Path:
    """Stage one pinned model or drafter snapshot from local, https tarball, or Hugging Face."""
    if source == "local":
        if not local_dir or not local_dir.is_dir():
            raise RuntimeError(f"--source local requires an existing directory for {label} (got {local_dir})")
        prepared = _prepare_model_dir(label, local_dir, workdir)
        if not (prepared / "config.json").is_file():
            raise RuntimeError(f"missing config.json in local {label} directory {local_dir}")
        return prepared

    if source == "http":
        if not http_url or not http_url.startswith(("https://", "http://")):
            raise RuntimeError(f"--source http requires a presigned URL for {label}")
        dest = workdir / "weights" / f"{repo.replace('/', '--')}-{rev[:12]}"
        ready_marker = dest / ".repro_ready.json"
        if ready_marker.is_file() and (dest / "config.json").is_file():
            meta = json.loads(ready_marker.read_text(encoding="utf-8"))
            if meta.get("revision") == rev and meta.get("url") == http_url:
                return dest.resolve()
        dest.mkdir(parents=True, exist_ok=True)
        archive_path = workdir / "weights" / f".{label}-{rev[:12]}.tar.gz"
        print(f"[repro] downloading {label} ({repo}@{rev[:12]}) via HTTP ...", file=sys.stderr, flush=True)
        with urllib.request.urlopen(http_url, timeout=600.0) as resp, archive_path.open("wb") as out_f:
            shutil.copyfileobj(resp, out_f, length=1024 * 1024)
        try:
            _safe_extract_tar(archive_path, dest)
        finally:
            try:
                archive_path.unlink()
            except OSError:
                pass
        # Allow either top-level config.json or a single nested directory containing config.json.
        snap = dest
        if not (snap / "config.json").is_file():
            subdirs = [p for p in dest.iterdir() if p.is_dir() and (p / "config.json").is_file()]
            if len(subdirs) == 1:
                snap = subdirs[0]
        if not (snap / "config.json").is_file():
            raise RuntimeError(f"staged HTTP archive for {label} missing config.json in {dest}")
        ready_marker.write_text(
            json.dumps(
                {"label": label, "repo": repo, "revision": rev, "url": http_url, "snapshot": str(snap.resolve())},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return snap.resolve()

    # Default: --source hf using huggingface_hub inside the pinned Docker image.
    hf_cache = (workdir / "hf_cache").resolve()
    hf_cache.mkdir(parents=True, exist_ok=True)
    snap_dir = hf_cache / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / rev
    ready_marker = hf_cache / f"READY.{label}.{rev}.json"
    if ready_marker.is_file() and (snap_dir / "config.json").is_file():
        return _prepare_model_dir(label, snap_dir, workdir)

    py_stage = (
        "import sys; from huggingface_hub import snapshot_download; "
        "p = snapshot_download(sys.argv[1], revision=sys.argv[2]); "
        "print(p)"
    )
    uid, gid = os.getuid(), os.getgid()
    cmd = [
        "docker",
        "run",
        "--rm",
        "--network",
        "host",
        "--user",
        "0",
        "-v",
        f"{hf_cache}:/hf",
        "-e",
        "HF_HOME=/hf",
        "-e",
        "HF_HUB_OFFLINE=0",
        "-e",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN=1",
    ]
    if os.environ.get("HF_TOKEN"):
        cmd.extend(["-e", f"HF_TOKEN={os.environ['HF_TOKEN']}"])
    cmd.extend(["--entrypoint", "python3", image, "-c", py_stage, repo, rev])
    print(f"[repro] staging {label} {repo}@{rev[:12]} via pinned container ...", file=sys.stderr, flush=True)
    subprocess.run(cmd, check=True)
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--user",
            "0",
            "-v",
            f"{hf_cache}:/hf",
            "--entrypoint",
            "chown",
            image,
            "-R",
            f"{uid}:{gid}",
            "/hf",
        ],
        check=True,
    )
    if not (snap_dir / "config.json").is_file():
        raise RuntimeError(f"HF snapshot for {label} missing config.json at expected pinned path {snap_dir}")
    ready_marker.write_text(
        json.dumps(
            {
                "label": label,
                "repo": repo,
                "revision": rev,
                "snapshot_dir": str(snap_dir),
                "staged_utc": utc_now_iso(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return _prepare_model_dir(label, snap_dir, workdir)


def stage_weights(
    spec: dict[str, Any],
    *,
    source: str,
    workdir: Path,
    weights_dir: Path | None,
    drafter_dir: Path | None,
    weights_url: str | None,
    drafter_url: str | None,
) -> tuple[Path, Path | None]:
    """Stage target weights (and drafter weights for SpecPilot or speculative vLLM builds)."""
    target_path = _stage_one_repo(
        label="target",
        repo=str(spec["model_repo"]),
        rev=str(spec["model_revision"]),
        image=str(spec["image"]),
        source=source,
        workdir=workdir,
        local_dir=weights_dir,
        http_url=weights_url,
    )
    drafter_path: Path | None = None
    if _spec_needs_drafter(spec):
        drafter_path = _stage_one_repo(
            label="drafter",
            repo=str(spec["drafter_repo"]),
            rev=str(spec["drafter_revision"]),
            image=str(spec["image"]),
            source=source,
            workdir=workdir,
            local_dir=drafter_dir,
            http_url=drafter_url,
        )
    return target_path, drafter_path


def http_get_text(
    url: str,
    timeout_s: float = 10.0,
    headers: dict[str, str] | None = None,
) -> tuple[int, str]:
    req = urllib.request.Request(url, headers=(dict(headers) if headers else {}), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        return e.code, body


def http_post_json(
    url: str,
    payload: dict[str, Any],
    timeout_s: float = 60.0,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(
        url,
        data=data,
        headers=req_headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, json.loads(raw)


def http_post_sse(
    url: str,
    payload: dict[str, Any],
    timeout_s: float = 60.0,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Send a streaming chat completion request and validate SSE framing + [DONE]."""
    data = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(
        url,
        data=data,
        headers=req_headers,
        method="POST",
    )
    chunks = 0
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason: str | None = None
    saw_done = False
    error_event: dict[str, Any] | None = None
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        if resp.status != 200:
            raise RuntimeError(f"SSE HTTP status {resp.status}")
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                saw_done = True
                break
            ev = json.loads(body)
            if "error" in ev:
                error_event = ev["error"]
                continue
            chunks += 1
            for ch in ev.get("choices") or []:
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    text_parts.append(str(delta["content"]))
                if delta.get("reasoning_content"):
                    reasoning_parts.append(str(delta["reasoning_content"]))
                if ch.get("finish_reason") is not None:
                    finish_reason = str(ch["finish_reason"])
    text = "".join(text_parts)
    reasoning_text = "".join(reasoning_parts)
    return {
        "chunks": chunks,
        "text": text,
        "reasoning_text": reasoning_text,
        "finish_reason": finish_reason,
        "saw_done": saw_done,
        "error": error_event,
        "ok": (
            error_event is None
            and saw_done
            and chunks > 0
            and bool(text.strip() or reasoning_text.strip())
            and finish_reason is not None
        ),
    }


def wait_replicas_ready(
    replica_urls: list[str],
    *,
    ready_path: str = "/health",
    timeout_s: float = 900.0,
    engine_procs: list[subprocess.Popen[Any]] | None = None,
) -> float:
    """Wait until every URL in replica_urls returns HTTP 200 on ready_path."""
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    while time.monotonic() < deadline:
        for idx, p in enumerate(engine_procs or []):
            if p is not None and p.poll() is not None:
                raise RuntimeError(f"engine replica {idx} exited early with code {p.returncode}")
        all_up = True
        for u in replica_urls:
            try:
                st, _ = http_get_text(u + ready_path, timeout_s=3.0)
                if st != 200:
                    all_up = False
                    break
            except OSError:
                all_up = False
                break
        if all_up:
            return round(time.monotonic() - t0, 3)
        time.sleep(0.1)
    raise TimeoutError(f"replicas {replica_urls} did not become ready within {timeout_s}s")


def wait_ready(
    replica_urls: list[str],
    router_url: str,
    *,
    ready_path: str = "/health",
    timeout_s: float = 900.0,
    router_proc: subprocess.Popen[Any] | None = None,
    engine_procs: list[subprocess.Popen[Any]] | None = None,
) -> float:
    """Wait until every replica answers 200 on ready_path and router /ready answers 200."""
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    while time.monotonic() < deadline:
        if router_proc is not None and router_proc.poll() is not None:
            raise RuntimeError(f"router exited early with code {router_proc.returncode}")
        for idx, p in enumerate(engine_procs or []):
            if p is not None and p.poll() is not None:
                raise RuntimeError(f"engine replica {idx} exited early with code {p.returncode}")
        all_up = True
        for u in replica_urls:
            try:
                st, _ = http_get_text(u + ready_path, timeout_s=3.0)
                if st != 200:
                    all_up = False
                    break
            except OSError:
                all_up = False
                break
        if all_up:
            try:
                st, _ = http_get_text(router_url + "/ready", timeout_s=3.0)
                if st == 200:
                    return round(time.monotonic() - t0, 3)
            except OSError:
                pass
        time.sleep(0.15)
    raise TimeoutError(f"fleet did not become ready within {timeout_s}s")


def scan_forbidden_logs(log_dir: Path, patterns: list[str]) -> dict[str, Any]:
    """Scan copy_*.log files for forbidden fallback or error patterns."""
    hits: list[dict[str, Any]] = []
    if patterns and log_dir.is_dir():
        for lp in sorted(log_dir.glob("copy_*.log")):
            text = lp.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), 1):
                for pat in patterns:
                    if pat in line:
                        hits.append({"file": lp.name, "line": lineno, "pattern": pat})
    return {
        "ok": len(hits) == 0,
        "patterns_checked": list(patterns),
        "hits": hits,
    }


def _build_long_prefix(conv_idx: int, block_chars: int, min_match_blocks: int) -> str:
    """Build a unique >=(min_match_blocks+1)*block_chars prefix so sticky prefix matching triggers."""
    target = (min_match_blocks + 1) * block_chars + 256
    unit = f"[conv-{conv_idx:03d}] System context block for multi-turn verification. "
    reps = (target // len(unit)) + 2
    return (unit * reps)[:target]


def run_verification(
    spec: dict[str, Any],
    *,
    router_url: str,
    replica_urls: list[str],
    workdir: Path,
) -> dict[str, Any]:
    """Run end-to-end verification: /v1/models, multi-turn sticky greedy, sampled SSE, /metrics, log scan."""
    verify_cfg = spec.get("verify") or {}
    router_cfg = spec.get("router") or {}
    req_timeout = float(verify_cfg.get("request_timeout_s") or 120.0)
    greedy_max_toks = int(verify_cfg.get("greedy_max_tokens") or 32)
    sampled_max_toks = int(verify_cfg.get("sampled_max_tokens") or 32)
    min_share = float(verify_cfg.get("min_share_of_mean") or 0.5)
    model_name = str(spec["served_model_name"])
    copies = len(replica_urls)
    client_api_key_env = _router_client_api_key_env(router_cfg)
    router_headers = _router_client_auth_headers(spec)
    router_auth_kw: dict[str, Any] = {"headers": router_headers} if router_headers else {}

    metrics_dir = workdir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # 1. Baseline /metrics snapshot on each replica.
    for i, u in enumerate(replica_urls):
        st, body = http_get_text(u + "/metrics", timeout_s=10.0)
        if st != 200:
            raise RuntimeError(f"replica {u}/metrics returned {st}")
        (metrics_dir / f"copy_{i}_start.txt").write_text(body, encoding="utf-8")

    # 2. Check /v1/models through router.
    st_m, body_m = http_get_text(router_url + "/v1/models", timeout_s=15.0, **router_auth_kw)
    if st_m != 200:
        raise RuntimeError(f"GET /v1/models failed with HTTP {st_m}")
    models_doc = json.loads(body_m)
    model_ids = [m.get("id") for m in (models_doc.get("data") or [])]
    models_ok = model_name in model_ids

    # 3. Turn-1 distinct greedy prompts (2 * primary copies) sent in parallel to exercise all primary copies.
    fb_n = int(spec.get("stock_fallback_replicas") or 0)
    primary_n = copies - fb_n
    block_chars = int(router_cfg.get("block_chars") or 1024)
    min_match = int(router_cfg.get("min_match_blocks") or 2)
    n_convs = max(primary_n * 2, 8)
    prefixes = [_build_long_prefix(i, block_chars, min_match) for i in range(n_convs)]

    def send_chat(
        messages: list[dict[str, str]],
        temp: float,
        max_toks: int,
        top_p: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": temp,
            "max_tokens": max_toks,
            "stream": False,
        }
        if top_p is not None:
            payload["top_p"] = top_p
        if temp == 0.0:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if extra:
            payload.update(extra)
        st, doc = http_post_json(
            router_url + "/v1/chat/completions",
            payload,
            timeout_s=req_timeout,
            **router_auth_kw,
        )
        ch = (doc.get("choices") or [{}])[0]
        content = ((ch.get("message") or {}).get("content") or "").strip()
        return {"status": st, "ok": st == 200 and bool(content), "content_len": len(content)}

    turn1_results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(max(primary_n, 1) * 2, 16)) as ex:
        futs = [
            ex.submit(
                send_chat,
                [
                    {"role": "system", "content": prefixes[i]},
                    {"role": "user", "content": f"Turn 1 check {i}: reply concisely."},
                ],
                0.0,
                greedy_max_toks,
            )
            for i in range(n_convs)
        ]
        for fut in futs:
            turn1_results.append(fut.result())

    # 4. Turn-2 follow-ups reusing exact turn-1 prefixes so sticky router hits by_score.
    turn2_results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(max(primary_n, 1), 8)) as ex:
        futs = [
            ex.submit(
                send_chat,
                [
                    {"role": "system", "content": prefixes[i]},
                    {"role": "user", "content": f"Turn 1 check {i}: reply concisely."},
                    {"role": "assistant", "content": f"Acknowledged turn 1 for conv {i}."},
                    {"role": "user", "content": f"Turn 2 follow-up {i}: summarize."},
                ],
                0.0,
                greedy_max_toks,
            )
            for i in range(n_convs)
        ]
        for fut in futs:
            turn2_results.append(fut.result())

    # 4b. Hybrid stock-fallback probes (logprobs=True routes to --stock-replicas).
    fallback_results: list[dict[str, Any]] = []
    if fb_n > 0:
        n_fb_probes = max(fb_n * 2, 2)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(n_fb_probes, 8)) as ex:
            futs = [
                ex.submit(
                    send_chat,
                    [{"role": "user", "content": f"Fallback logprobs probe {i}: reply concisely."}],
                    0.0,
                    greedy_max_toks,
                    None,
                    {"logprobs": True, "top_logprobs": 1},
                )
                for i in range(n_fb_probes)
            ]
            for fut in futs:
                fallback_results.append(fut.result())

    # 5. Sampled streaming SSE checks: T=0.7 (thinking off -> content) and T=1.0, top_p=0.95 (thinking on).
    sse_t07 = http_post_sse(
        router_url + "/v1/chat/completions",
        {
            "model": model_name,
            "messages": [{"role": "user", "content": "Write two short sentences about distributed caching."}],
            "temperature": 0.7,
            "max_tokens": sampled_max_toks,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout_s=req_timeout,
        **router_auth_kw,
    )
    sse_t10 = http_post_sse(
        router_url + "/v1/chat/completions",
        {
            "model": model_name,
            "messages": [{"role": "user", "content": "Give two short tips for reliable API deployments."}],
            "temperature": 1.0,
            "top_p": 0.95,
            "max_tokens": sampled_max_toks,
            "stream": True,
        },
        timeout_s=req_timeout,
        **router_auth_kw,
    )

    # 6. End /metrics snapshot + vendored check_copies.py proof.
    end_files: list[str] = []
    for i, u in enumerate(replica_urls):
        st, body = http_get_text(u + "/metrics", timeout_s=10.0)
        if st != 200:
            raise RuntimeError(f"replica {u}/metrics returned {st}")
        p = metrics_dir / f"copy_{i}_end.txt"
        p.write_text(body, encoding="utf-8")
        end_files.append(str(p))

    primary_end_files = end_files[:-fb_n] if fb_n > 0 else end_files
    copies_verdict = check_copies.check(primary_end_files, primary_n, min_share)
    stock_copies_verdict = check_copies.check(end_files[-fb_n:], fb_n, min_share) if fb_n > 0 else None

    # 7. Router stats verification.
    st_s, body_s = http_get_text(router_url + "/router/stats", timeout_s=10.0, **router_auth_kw)
    if st_s != 200:
        raise RuntimeError(f"GET /router/stats returned {st_s}")
    rstats = json.loads(body_s)
    reps = rstats.get("replicas") or []
    ready_primary = sum(1 for r in reps if r.get("ready"))
    picks_by_score = sum(int(r.get("picks_by_score") or 0) for r in reps)
    picks_by_rotation = sum(int(r.get("picks_by_rotation") or 0) for r in reps)
    truncated_streams = int(rstats.get("truncated_streams") or 0)
    homes_total = sum(int(r.get("homes") or 0) for r in reps)
    max_open_per_replica = int(rstats.get("max_open_per_replica") or 0)
    raw_wow = rstats.get("work_open_weight")
    if raw_wow is None:
        work_open_weight: int | None = None
    elif isinstance(raw_wow, bool) or not isinstance(raw_wow, int) or raw_wow < 0:
        raise RuntimeError(f"GET /router/stats returned invalid work_open_weight: {raw_wow!r}")
    else:
        work_open_weight = raw_wow
    rejected_429 = int(rstats.get("rejected_429") or 0)
    rejected_429_per_replica = int(rstats.get("rejected_429_per_replica") or 0)
    sf_reps = ((rstats.get("stock_fallback") or {}).get("replicas") or [])
    stalls_total = sum(int(r.get("stalls") or 0) for r in reps) + sum(
        int(r.get("stalls") or 0) for r in sf_reps
    )

    stock_fallback_doc: dict[str, Any] | None = None
    ready_stock = 0
    fallback_ok = True
    if fb_n > 0:
        sf = rstats.get("stock_fallback") or {}
        ready_stock = int(sf.get("ready") or 0)
        stock_routed = int(sf.get("routed") or 0)
        stock_unavail = int(sf.get("unavailable") or 0)
        stock_reasons = sf.get("reasons") or {}
        probes_ok = sum(1 for r in fallback_results if r["ok"])
        fallback_ok = bool(
            probes_ok == len(fallback_results)
            and ready_stock == fb_n
            and stock_routed >= len(fallback_results)
            and stock_unavail == 0
            and stock_copies_verdict is not None
            and stock_copies_verdict.get("ok")
        )
        stock_fallback_doc = {
            "ok": fallback_ok,
            "probes_ok": probes_ok,
            "probes_total": len(fallback_results),
            "ready": ready_stock,
            "expected": fb_n,
            "routed": stock_routed,
            "unavailable": stock_unavail,
            "reasons": stock_reasons,
            "check_copies": stock_copies_verdict,
        }
    ready_count = ready_primary + ready_stock

    # 8. Forbidden log pattern check (e.g., silent greedy fallback under SpecPilot).
    forbidden_patterns = [str(p) for p in (spec.get("forbidden_log_patterns") or [])]
    log_scan = scan_forbidden_logs(workdir / "logs", forbidden_patterns)

    sticky_ok = (router_cfg.get("policy") not in ("prefix", "least-homes", "least-homes-work")) or (picks_by_score > 0)
    greedy_ok = all(r["ok"] for r in turn1_results) and all(r["ok"] for r in turn2_results)
    sampled_ok = bool(sse_t07["ok"] and sse_t10["ok"])
    router_ok = (
        (ready_primary == primary_n)
        and (ready_stock == fb_n)
        and sticky_ok
        and (truncated_streams == 0)
        and (stalls_total == 0)
    )
    overall_ok = bool(
        models_ok
        and greedy_ok
        and sampled_ok
        and copies_verdict.get("ok")
        and router_ok
        and log_scan["ok"]
        and fallback_ok
    )

    result: dict[str, Any] = {
        "ok": overall_ok,
        "models": {"ok": models_ok, "expected": model_name, "listed": model_ids},
        "greedy_multiturn": {
            "ok": greedy_ok,
            "turn1_ok": sum(1 for r in turn1_results if r["ok"]),
            "turn1_total": len(turn1_results),
            "turn2_ok": sum(1 for r in turn2_results if r["ok"]),
            "turn2_total": len(turn2_results),
        },
        "sampled_sse": {
            "ok": sampled_ok,
            "t07": {k: sse_t07[k] for k in ("ok", "chunks", "finish_reason", "saw_done", "error")},
            "t10_top_p_095": {k: sse_t10[k] for k in ("ok", "chunks", "finish_reason", "saw_done", "error")},
        },
        "check_copies": copies_verdict,
        "router_stats": {
            "ok": router_ok,
            "policy": router_cfg.get("policy"),
            "ready_replicas": ready_count,
            "expected_replicas": copies,
            "picks_by_score": picks_by_score,
            "picks_by_rotation": picks_by_rotation,
            "truncated_streams": truncated_streams,
            "stalls_total": stalls_total,
            "homes_total": homes_total,
            "max_open_per_replica": max_open_per_replica,
            "work_open_weight": work_open_weight,
            "rejected_429": rejected_429,
            "rejected_429_per_replica": rejected_429_per_replica,
            "client_api_key_env": client_api_key_env,
            "client_auth_configured": router_headers is not None,
        },
        "forbidden_logs": log_scan,
    }
    if stock_fallback_doc is not None:
        result["stock_fallback"] = stock_fallback_doc
    return result


class _MockEngineServer:
    """Pure-stdlib mock OpenAI + Prometheus engine for CPU clean-box rehearsal."""

    def __init__(self, idx: int, port: int, model_name: str, engine: str, log_path: Path) -> None:
        self.idx = idx
        self.port = port
        self.model_name = model_name
        self.engine = engine
        self.log_path = log_path
        self._lock = threading.Lock()
        self.completed = 0
        self._httpd: socketserver.ThreadingTCPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self, extra_log_line: str | None = None) -> None:
        parent = self
        with self.log_path.open("a", encoding="utf-8") as lf:
            lf.write(f"[mock-copy-{self.idx}] started engine={self.engine} port={self.port}\n")
            if extra_log_line:
                lf.write(extra_log_line + "\n")

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send(200, b'{"status":"ok"}')
                elif self.path == "/ready":
                    self._send(404, b'{"error":"not found"}')
                elif self.path == "/v1/models":
                    doc = {"object": "list", "data": [{"id": parent.model_name, "object": "model"}]}
                    self._send(200, json.dumps(doc).encode("utf-8"))
                elif self.path == "/metrics":
                    with parent._lock:
                        n = parent.completed
                    if parent.engine in ("sglang", "specpilot"):
                        txt = f'sglang:num_requests_total{{dp_rank="0"}} {n}\n'
                    else:
                        txt = (
                            f'vllm:num_requests_running{{engine="0"}} 0\n'
                            f'vllm:num_requests_waiting{{engine="0"}} 0\n'
                            f'vllm:request_success_total{{engine="0",finished_reason="stop"}} {n}\n'
                        )
                    self._send(200, txt.encode("utf-8"), "text/plain; version=0.0.4")
                else:
                    self._send(404, b'{"error":"unknown"}')

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req = json.loads(raw.decode("utf-8"))
                stream = bool(req.get("stream", False))
                temp = float(req.get("temperature", 0.0))
                reply = f"Mock reply from copy {parent.idx} ({parent.engine}) at T={temp}."
                time.sleep(0.03)
                with parent._lock:
                    parent.completed += 1
                    rid = f"chatcmpl-mock-{parent.idx}-{parent.completed}"

                if not stream:
                    doc = {
                        "id": rid,
                        "object": "chat.completion",
                        "model": parent.model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": reply},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 16, "completion_tokens": 8, "total_tokens": 24},
                    }
                    self._send(200, json.dumps(doc).encode("utf-8"))
                    return

                ev1 = {
                    "id": rid,
                    "object": "chat.completion.chunk",
                    "model": parent.model_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": reply}, "finish_reason": None}],
                }
                ev2 = {
                    "id": rid,
                    "object": "chat.completion.chunk",
                    "model": parent.model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                payload = (
                    f"data: {json.dumps(ev1)}\n\n"
                    f"data: {json.dumps(ev2)}\n\n"
                    "data: [DONE]\n\n"
                ).encode("utf-8")
                self._send(200, payload, "text/event-stream")

        class ReusableTCPServer(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._httpd = ReusableTCPServer(("127.0.0.1", self.port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


def terminate_process_group(proc: subprocess.Popen[Any] | None, timeout_s: float = 10.0) -> None:
    if proc is None:
        return
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except PermissionError:
        proc.terminate()
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        proc.wait(timeout=5.0)


def run_mock_clean_box(
    build_name: str,
    spec: dict[str, Any],
    *,
    vendored_sha: dict[str, str],
    workdir: Path,
    gpus_spec: str | None = None,
    keep_running: bool = False,
    replace_running: bool = False,
    mock_inject_log_line: str | None = None,
) -> dict[str, Any]:
    """Run full clean-box verification on CPU using mock engines + REAL vendored router."""
    workdir = workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    if replace_running:
        stop_recorded_fleet(workdir)

    log_dir = workdir / "logs"
    if log_dir.is_dir():
        for old_log in log_dir.glob("copy_*.log"):
            old_log.unlink()
    log_dir.mkdir(parents=True, exist_ok=True)

    copies = int(spec["copies"])
    tp = int(spec["tp"])
    norm_gpus, _, gpu_groups = resolve_gpu_selection(gpus_spec, copies=copies, tp=tp)
    router_port = int(spec["router"]["port"])
    base_port = int(spec["router"]["base_port"])
    replica_ports = [base_port + grp[0] for grp in gpu_groups]
    if router_port in replica_ports:
        raise ValueError(f"router port {router_port} collides with replica ports {replica_ports}")
    replica_urls = [f"http://127.0.0.1:{p}" for p in replica_ports]
    router_host = _router_host(spec["router"])
    router_url = _router_probe_url(spec["router"])

    busy = [
        p
        for p, h in [(router_port, router_host), *[(rp, "127.0.0.1") for rp in replica_ports]]
        if not check_port_free(p, host=h)
    ]
    if busy:
        raise RuntimeError(
            f"mock clean-box ports already in use: {busy} (pass --replace-running to replace a live fleet)"
        )

    waves = compute_boot_waves(
        copies,
        bool(spec.get("boot_first_alone", False)),
        int(spec.get("boot_concurrency") or copies),
    )
    mocks: list[_MockEngineServer] = []
    for i in range(copies):
        _, rep_spec = replica_spec_for_index(spec, i)
        mocks.append(
            _MockEngineServer(
                i,
                replica_ports[i],
                str(rep_spec["served_model_name"]),
                str(rep_spec["engine"]),
                log_dir / f"copy_{i}.log",
            )
        )

    router_proc: subprocess.Popen[Any] | None = None
    router_log = (log_dir / "router.log").open("wb")
    stop_event = threading.Event()
    serving_idle = False

    def _on_sig(signum: int, _frame: Any) -> None:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        stop_event.set()
        if not serving_idle:
            raise SystemExit(128 + signum)

    prev_int = signal.signal(signal.SIGINT, _on_sig)
    prev_term = signal.signal(signal.SIGTERM, _on_sig)

    try:
        wave_timestamps: list[dict[str, Any]] = []
        for wave_idx, wave in enumerate(waves):
            t_start = time.monotonic()
            for r_idx in wave:
                inject = mock_inject_log_line if r_idx == 0 else None
                mocks[r_idx].start(extra_log_line=inject)
            wave_urls = [replica_urls[r_idx] for r_idx in wave]
            wait_replicas_ready(wave_urls, ready_path=str(spec["router"]["ready_path"]), timeout_s=15.0)
            t_ready = time.monotonic()
            wave_timestamps.append(
                {
                    "wave": wave_idx,
                    "replicas": wave,
                    "started_monotonic": round(t_start, 6),
                    "ready_monotonic": round(t_ready, 6),
                }
            )
            if len(waves) > 1 and wave_idx == 0:
                time.sleep(0.01)

        router_cmd = build_router_cmd(spec, replica_urls, use_numactl=False)
        env = dict(os.environ)
        env["SERVE_DRAIN_S"] = "5"
        router_proc = subprocess.Popen(
            router_cmd,
            stdout=router_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
        write_fleet_state(
            workdir,
            build_name=build_name,
            mode="mock-clean-box",
            router_pid=router_proc.pid,
            containers=[],
            ports=[router_port, *replica_ports],
        )
        boot_s = wait_ready(
            replica_urls,
            router_url,
            ready_path=str(spec["router"]["ready_path"]),
            timeout_s=30.0,
            router_proc=router_proc,
        )
        # Wall time from the first wave start to replicas + router ready (cold boot incl. compile/graph capture).
        boot_total_s = round(time.monotonic() - wave_timestamps[0]["started_monotonic"], 3) if wave_timestamps else boot_s
        ver = run_verification(spec, router_url=router_url, replica_urls=replica_urls, workdir=workdir)
        receipt = {
            "schema": "qwen38.repro.receipt.v2",
            "mode": "mock-clean-box",
            "timestamp_utc": utc_now_iso(),
            "build": build_name,
            "engine": spec["engine"],
            "image": spec["image"],
            "model_repo": spec["model_repo"],
            "model_revision": spec["model_revision"],
            "drafter_repo": spec.get("drafter_repo"),
            "drafter_revision": spec.get("drafter_revision"),
            "layout": spec["layout"],
            "tp": int(spec["tp"]),
            "gpus": norm_gpus,
            "replica_gpus": gpu_groups,
            "max_num_seqs": spec["max_num_seqs"],
            "max_model_len": spec["max_model_len"],
            "max_total_tokens": spec.get("max_total_tokens"),
            "language_model_only": bool(spec.get("language_model_only", False)),
            "client_api_key_env": _router_client_api_key_env(spec["router"]),
            "client_auth_configured": _router_client_auth_headers(spec) is not None,
            "boot_waves": waves,
            "wave_boot_timestamps": wave_timestamps,
            "router_url": router_url,
            "replica_urls": replica_urls,
            "boot_ready_s": boot_s,
            "boot_total_s": boot_total_s,
            "vendored_sha256": vendored_sha,
            "verification": ver,
            "ok": bool(ver["ok"]),
        }
        (workdir / "repro_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

        if keep_running and receipt["ok"]:
            serving_idle = True
            if not stop_event.is_set():
                print(json.dumps({"ready": True, "build": build_name, "router_url": router_url}), flush=True)
            while not stop_event.is_set():
                if router_proc.poll() is not None:
                    raise RuntimeError(f"router exited while serving (rc={router_proc.returncode})")
                stop_event.wait(0.2)
        return receipt
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            terminate_process_group(router_proc)
            router_log.close()
            for m in mocks:
                m.stop()
            clear_fleet_state(workdir)
        finally:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)


def _prepare_cache_dirs(cache_root: Path, copies: int) -> None:
    for sub in ("triton", "inductor", "deep_gemm", "nv"):
        (cache_root / "shared" / sub).mkdir(parents=True, exist_ok=True)
    for i in range(copies):
        (cache_root / f"gpu{i}" / "sglang" / "jit").mkdir(parents=True, exist_ok=True)
        (cache_root / f"gpu{i}" / "sglang" / "cache").mkdir(parents=True, exist_ok=True)
        (cache_root / f"gpu{i}" / "torch_extensions").mkdir(parents=True, exist_ok=True)


def run_live(
    build_name: str,
    spec: dict[str, Any],
    *,
    vendored_sha: dict[str, str],
    source: str,
    workdir: Path,
    weights_dir: Path | None,
    drafter_dir: Path | None,
    weights_url: str | None,
    drafter_url: str | None,
    specpilot_tree: Path | None,
    specpilot_venv: Path | None,
    gpus_spec: str | None = None,
    use_pin: bool,
    keep_running: bool,
    target_overlay_src: Path | None = None,
    replace_running: bool,
    skip_verify: bool,
    allow_greedy_only: bool,
) -> dict[str, Any]:
    """Full clean-box Docker pull -> stage weights -> pin -> wave boot -> verify."""
    workdir = workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    if replace_running:
        stop_recorded_fleet(workdir)

    log_dir = workdir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    cache_root = workdir / "cache"
    copies = int(spec["copies"])
    tp = int(spec["tp"])
    norm_gpus, _, _ = resolve_gpu_selection(gpus_spec, copies=copies, tp=tp)
    _prepare_cache_dirs(cache_root, copies)

    topo = pin_plan.discover_topology()
    plan = pin_plan.build_pin_plan(
        topo,
        layout=str(spec["layout"]),
        gpus_spec=norm_gpus,
        base_port=int(spec["router"]["base_port"]),
        router_port=int(spec["router"]["port"]),
        port_by_gpu=True,
    )
    (workdir / "pin_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    replica_ports = [int(s["port"]) for s in plan["servers"]]
    replica_urls = [f"http://127.0.0.1:{p}" for p in replica_ports]
    router_port = int(spec["router"]["port"])
    router_url = _router_probe_url(spec["router"])
    nccl_ports = compute_replica_nccl_ports(spec, plan)
    required_ports = validate_fleet_ports(router_port, replica_ports, nccl_ports)

    preflight = preflight_live(spec, workdir, source, required_ports)
    ensure_docker_image(str(spec["image"]))
    if spec.get("stock_fallback_replicas"):
        ensure_docker_image(str(spec["_fallback_spec"]["image"]))

    staged_weights, staged_drafter = stage_weights(
        spec,
        source=source,
        workdir=workdir,
        weights_dir=weights_dir,
        drafter_dir=drafter_dir,
        weights_url=weights_url,
        drafter_url=drafter_url,
    )
    overlay_dir: Path | None = None
    if spec.get("target_overlay"):
        if target_overlay_src is None:
            raise ValueError("this build pins target_overlay; pass --target-overlay-dir")
        overlay_dir = build_target_overlay(spec, staged_weights, target_overlay_src, workdir)

    waves = compute_boot_waves(
        copies,
        bool(spec.get("boot_first_alone", False)),
        int(spec.get("boot_concurrency") or copies),
    )

    containers: list[str] = []
    engine_procs: list[subprocess.Popen[Any] | None] = [None] * copies
    engine_logs: list[Any] = []
    engine_cmds: list[list[str]] = [[] for _ in range(copies)]
    router_proc: subprocess.Popen[Any] | None = None
    router_log = (log_dir / "router.log").open("wb")
    stop_event = threading.Event()
    serving_idle = False

    def _on_sig(signum: int, _frame: Any) -> None:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        stop_event.set()
        if not serving_idle:
            raise SystemExit(128 + signum)

    prev_int = signal.signal(signal.SIGINT, _on_sig)
    prev_term = signal.signal(signal.SIGTERM, _on_sig)

    try:
        health_timeout = float((spec.get("verify") or {}).get("health_timeout_s") or 900.0)
        wave_timestamps: list[dict[str, Any]] = []
        for wave_idx, wave in enumerate(waves):
            t_start = time.monotonic()
            for i in wave:
                srv = plan["servers"][i]
                _, rep_spec = replica_spec_for_index(spec, i)
                cname = f"qwen38-repro-{os.getpid()}-copy{i}"
                containers.append(cname)
                cmd = build_engine_container_cmd(
                    rep_spec,
                    srv,
                    replica_idx=i,
                    container_name=cname,
                    weights_host_dir=staged_weights,
                    target_overlay_dir=(overlay_dir if rep_spec.get("target_overlay") else None),
                    drafter_host_dir=(staged_drafter if _spec_needs_drafter(rep_spec) else None),
                    cache_root=(cache_root if rep_spec["engine"] == "specpilot" else None),
                    specpilot_tree=(specpilot_tree if rep_spec["engine"] == "specpilot" else None),
                    specpilot_venv=(specpilot_venv if rep_spec["engine"] == "specpilot" else None),
                    use_pin=use_pin,
                    allow_greedy_only=allow_greedy_only,
                    nccl_port=nccl_ports[i],
                )
                lf = (log_dir / f"copy_{i}.log").open("wb")
                engine_logs.append(lf)
                p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
                engine_procs[i] = p
                engine_cmds[i] = cmd
            write_fleet_state(
                workdir,
                build_name=build_name,
                mode="live",
                router_pid=None,
                containers=containers,
                ports=required_ports,
            )
            wave_urls = [replica_urls[i] for i in wave]
            wait_replicas_ready(
                wave_urls,
                ready_path=str(spec["router"]["ready_path"]),
                timeout_s=health_timeout,
                engine_procs=[p for p in engine_procs if p is not None],
            )
            t_ready = time.monotonic()
            wave_timestamps.append(
                {
                    "wave": wave_idx,
                    "replicas": wave,
                    "started_monotonic": round(t_start, 3),
                    "ready_monotonic": round(t_ready, 3),
                }
            )

        router_cmd = build_router_cmd(
            spec,
            replica_urls,
            router_plan=plan["router"],
            use_numactl=use_pin and numactl_allowed(plan["router"]),
        )
        router_proc = subprocess.Popen(
            router_cmd,
            stdout=router_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        write_fleet_state(
            workdir,
            build_name=build_name,
            mode="live",
            router_pid=router_proc.pid,
            containers=containers,
            ports=required_ports,
        )

        boot_s = wait_ready(
            replica_urls,
            router_url,
            ready_path=str(spec["router"]["ready_path"]),
            timeout_s=health_timeout,
            router_proc=router_proc,
            engine_procs=[p for p in engine_procs if p is not None],
        )
        # Wall time from the first wave start to replicas + router ready (cold boot incl. compile/graph capture).
        boot_total_s = round(time.monotonic() - wave_timestamps[0]["started_monotonic"], 3) if wave_timestamps else boot_s

        ver = (
            {"ok": True, "skipped": True}
            if skip_verify
            else run_verification(spec, router_url=router_url, replica_urls=replica_urls, workdir=workdir)
        )
        receipt = {
            "schema": "qwen38.repro.receipt.v2",
            "mode": "live",
            "timestamp_utc": utc_now_iso(),
            "build": build_name,
            "engine": spec["engine"],
            "image": spec["image"],
            "model_repo": spec["model_repo"],
            "model_revision": spec["model_revision"],
            "drafter_repo": spec.get("drafter_repo"),
            "drafter_revision": spec.get("drafter_revision"),
            "weights_dir": str(staged_weights),
            "drafter_dir": str(staged_drafter) if staged_drafter else None,
            "layout": spec["layout"],
            "tp": int(spec["tp"]),
            "gpus": norm_gpus,
            "replica_gpus": [s["gpus"] for s in plan["servers"]],
            "max_num_seqs": spec["max_num_seqs"],
            "max_model_len": spec["max_model_len"],
            "max_total_tokens": spec.get("max_total_tokens"),
            "language_model_only": bool(spec.get("language_model_only", False)),
            "client_api_key_env": _router_client_api_key_env(spec["router"]),
            "client_auth_configured": _router_client_auth_headers(spec) is not None,
            "boot_waves": waves,
            "wave_boot_timestamps": wave_timestamps,
            "router_url": router_url,
            "replica_urls": replica_urls,
            "nccl_ports": nccl_ports,
            "boot_ready_s": boot_s,
            "boot_total_s": boot_total_s,
            "preflight": preflight,
            "vendored_sha256": vendored_sha,
            "verification": ver,
            "ok": bool(ver["ok"]),
        }
        (workdir / "repro_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

        if keep_running and receipt["ok"]:
            serving_idle = True
            if not stop_event.is_set():
                print(f"[repro] READY at {router_url}/v1 (Ctrl-C or SIGTERM to stop cleanly)", file=sys.stderr, flush=True)
            keeper = EngineKeeper(
                engine_cmds, replica_urls, engine_procs, engine_logs, ready_path=str(spec["router"]["ready_path"])
            )
            while not stop_event.is_set():
                if router_proc.poll() is not None:
                    print(f"[repro] router exited (rc={router_proc.returncode}); restarting it", file=sys.stderr, flush=True)
                    router_proc = subprocess.Popen(
                        router_cmd, stdout=router_log, stderr=subprocess.STDOUT, start_new_session=True
                    )
                    write_fleet_state(workdir, build_name=build_name, mode="live", router_pid=router_proc.pid,
                                      containers=containers, ports=required_ports)
                    stop_event.wait(5.0)
                keeper.tick()
                stop_event.wait(2.0)
        return receipt
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            terminate_process_group(router_proc)
            router_log.close()
            for cname in containers:
                subprocess.run(["docker", "rm", "-f", cname], capture_output=True, check=False)
            for p in engine_procs:
                terminate_process_group(p, timeout_s=5.0)
            for lf in engine_logs:
                lf.close()
            clear_fleet_state(workdir)
        finally:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)


def numactl_allowed(router_plan: dict[str, Any]) -> bool:
    """Some hosts forbid memory binding. The router then runs unpinned instead of failing to start."""
    prefix = list(router_plan.get("numactl_prefix") or router_plan.get("numactl") or ["numactl", "--membind=0"])
    try:
        ok = subprocess.run([*prefix, "true"], capture_output=True, check=False).returncode == 0
    except OSError:
        ok = False
    if not ok:
        print("[repro] numactl is not permitted here; the router runs unpinned", file=sys.stderr, flush=True)
    return ok


class EngineKeeper:
    """Keeps every engine copy alive while serving: restarts one that exited or stopped answering its health check.

    The router stops sending to a copy as soon as its health check fails and takes it back when it passes again.
    """

    HUNG_S = 180.0          # a copy that served before and has not answered for this long is replaced
    BOOT_S = 2700.0         # how long a restarted copy may take to answer
    BACKOFF_S = (5.0, 15.0, 60.0)

    def __init__(self, cmds: list[list[str]], urls: list[str], procs: list[Any], logs: list[Any], *, ready_path: str,
                 spawn: Any = None, remove: Any = None, healthy: Any = None, clock: Any = time.monotonic) -> None:
        self.cmds, self.urls, self.procs, self.logs, self.ready_path = cmds, urls, procs, logs, ready_path
        self.spawn = spawn or (lambda i: subprocess.Popen(
            cmds[i], stdout=logs[i], stderr=subprocess.STDOUT, start_new_session=True))
        self.remove = remove or (lambda i: subprocess.run(
            ["docker", "rm", "-f", cmds[i][cmds[i].index("--name") + 1]], capture_output=True, check=False))
        self.healthy = healthy or self._healthy
        self.clock = clock
        now = clock()
        self.seen = [now] * len(cmds)       # last time the copy answered (or was started)
        self.booting = [False] * len(cmds)
        self.retry_at = [0.0] * len(cmds)
        self.fails = [0] * len(cmds)        # restarts in a row without a healthy answer
        self.restarts = 0

    def _healthy(self, i: int) -> bool:
        try:
            with urllib.request.urlopen(self.urls[i] + self.ready_path, timeout=10) as r:
                return r.status == 200
        except OSError:
            return False

    def tick(self) -> None:
        for i in range(len(self.cmds)):
            now = self.clock()
            if now < self.retry_at[i]:
                continue
            exited = self.procs[i] is None or self.procs[i].poll() is not None
            if not exited and self.healthy(i):
                self.seen[i], self.booting[i], self.fails[i] = self.clock(), False, 0
                continue
            if not exited and now - self.seen[i] < (self.BOOT_S if self.booting[i] else self.HUNG_S):
                continue
            if self.procs[i] is not None:
                self.remove(i)
                if self.procs[i] is not None:
                    terminate_process_group(self.procs[i], timeout_s=5.0)
                self.procs[i] = None
                self.booting[i] = True
                self.retry_at[i] = now + self.BACKOFF_S[min(self.fails[i], len(self.BACKOFF_S) - 1)]
                self.fails[i] += 1
                print(f"[repro] copy {i} {'exited' if exited else 'stopped answering'}; restarting it", file=sys.stderr, flush=True)
                continue
            self.procs[i] = self.spawn(i)
            self.seen[i] = now
            self.restarts += 1


def build_dry_run_plan(
    build_name: str,
    spec: dict[str, Any],
    *,
    vendored_sha: dict[str, str],
    workdir: Path,
    weights_dir: Path | None,
    drafter_dir: Path | None,
    specpilot_tree: Path | None,
    specpilot_venv: Path | None,
    gpus_spec: str | None = None,
    use_pin: bool,
    mock_8xh100: bool,
    mock_gpus: int | None,
    allow_greedy_only: bool,
    target_overlay_src: Path | None = None,
) -> dict[str, Any]:
    """Produce full validated execution plan without touching Docker, network, or disk."""
    overlay_dir: Path | None = None
    if spec.get("target_overlay"):
        if target_overlay_src is None:
            raise ValueError("this build pins target_overlay; pass --target-overlay-dir")
        overlay_dir = target_overlay_dir_for(spec, workdir)
    copies = int(spec["copies"])
    tp = int(spec["tp"])
    norm_gpus, selected_gpus, _ = resolve_gpu_selection(gpus_spec, copies=copies, tp=tp)
    if mock_gpus is not None:
        topo_mock_gpus: int | None = mock_gpus
    elif mock_8xh100:
        topo_mock_gpus = None
    else:
        min_gpus = copies * tp
        if selected_gpus is not None:
            min_gpus = max(min_gpus, max(selected_gpus) + 1)
        topo_mock_gpus = min_gpus
    topo = pin_plan.discover_topology(
        mock_8xh100=mock_8xh100,
        mock_gpus=topo_mock_gpus,
    )
    plan = pin_plan.build_pin_plan(
        topo,
        layout=str(spec["layout"]),
        gpus_spec=norm_gpus,
        base_port=int(spec["router"]["base_port"]),
        router_port=int(spec["router"]["port"]),
        port_by_gpu=True,
    )
    staged_path = (
        weights_dir.resolve()
        if weights_dir
        else (workdir / "hf_cache" / "hub" / f"models--{spec['model_repo'].replace('/', '--')}" / "snapshots" / spec["model_revision"])
    )
    staged_drafter: Path | None = None
    if _spec_needs_drafter(spec):
        staged_drafter = (
            drafter_dir.resolve()
            if drafter_dir
            else (workdir / "hf_cache" / "hub" / f"models--{spec['drafter_repo'].replace('/', '--')}" / "snapshots" / spec["drafter_revision"])
        )
    cache_root = workdir / "cache"
    replica_ports = [int(s["port"]) for s in plan["servers"]]
    router_port = int(spec["router"]["port"])
    nccl_ports = compute_replica_nccl_ports(spec, plan)
    validate_fleet_ports(router_port, replica_ports, nccl_ports)
    docker_cmds: list[list[str]] = []
    replica_roles: list[str] = []
    for i, srv in enumerate(plan["servers"]):
        role, rep_spec = replica_spec_for_index(spec, i)
        replica_roles.append(role)
        docker_cmds.append(
            build_engine_container_cmd(
                rep_spec,
                srv,
                replica_idx=i,
                container_name=f"qwen38-repro-copy{i}",
                weights_host_dir=staged_path,
                target_overlay_dir=(overlay_dir if rep_spec.get("target_overlay") else None),
                drafter_host_dir=(staged_drafter if _spec_needs_drafter(rep_spec) else None),
                cache_root=(cache_root if rep_spec["engine"] == "specpilot" else None),
                specpilot_tree=(specpilot_tree if rep_spec["engine"] == "specpilot" else None),
                specpilot_venv=(specpilot_venv if rep_spec["engine"] == "specpilot" else None),
                use_pin=use_pin,
                allow_greedy_only=allow_greedy_only,
                nccl_port=nccl_ports[i],
            )
        )
    replica_urls = [f"http://127.0.0.1:{p}" for p in replica_ports]
    router_cmd = build_router_cmd(spec, replica_urls, router_plan=plan["router"], use_numactl=use_pin)
    waves = compute_boot_waves(
        int(spec["copies"]),
        bool(spec.get("boot_first_alone", False)),
        int(spec.get("boot_concurrency") or spec["copies"]),
    )
    return {
        "schema": "qwen38.repro.plan.v2",
        "ok": True,
        "mode": "dry-run",
        "timestamp_utc": utc_now_iso(),
        "build": build_name,
        "status": spec["status"],
        "engine": spec["engine"],
        "image": spec["image"],
        "model_repo": spec["model_repo"],
        "model_revision": spec["model_revision"],
        "drafter_repo": spec.get("drafter_repo"),
        "drafter_revision": spec.get("drafter_revision"),
        "layout": spec["layout"],
        "tp": int(spec["tp"]),
        "gpus": norm_gpus,
        "replica_gpus": [s["gpus"] for s in plan["servers"]],
        "max_num_seqs": spec["max_num_seqs"],
        "max_model_len": spec["max_model_len"],
        "gpu_memory_utilization": spec.get("gpu_memory_utilization"),
        "max_total_tokens": spec.get("max_total_tokens"),
        "language_model_only": bool(spec.get("language_model_only", False)),
        "client_api_key_env": _router_client_api_key_env(spec["router"]),
        "client_auth_configured": _router_client_auth_headers(spec) is not None,
        "stock_fallback_replicas": spec.get("stock_fallback_replicas", 0),
        "replica_roles": replica_roles,
        "boot_waves": waves,
        "router_url": _router_probe_url(spec["router"]),
        "replica_urls": replica_urls,
        "nccl_ports": nccl_ports,
        "vendored_sha256": vendored_sha,
        "pin_plan": plan,
        "docker_commands": docker_cmds,
        "router_command": router_cmd,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="repro.sh",
        description="One-command clean-box reproduction of the current best Qwen3.8-27B-FP8 8xH100 build.",
    )
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to best_build.json")
    ap.add_argument("--build", default=None, help="Build key in manifest (default: manifest default_build)")
    ap.add_argument("--allow-candidate", action="store_true", help="Allow running a non-promoted candidate build")
    ap.add_argument("--allow-greedy-only", action="store_true", help="Allow greedy-only runs (disables K001 sampling assert)")
    ap.add_argument("--source", choices=("hf", "local", "http"), default="hf", help="Weight source (default: hf)")
    ap.add_argument("--weights-dir", type=Path, default=None, help="Existing local target snapshot directory (--source local)")
    ap.add_argument("--drafter-dir", type=Path, default=None, help="Existing local drafter snapshot directory (--source local)")
    ap.add_argument("--weights-url", default=None, help="Presigned HTTPS tarball URL for target weights (--source http)")
    ap.add_argument("--drafter-url", default=None, help="Presigned HTTPS tarball URL for drafter weights (--source http)")
    ap.add_argument("--specpilot-tree", type=Path, default=None, help="Host path to SpecPilot full sglang tree to mount read-only")
    ap.add_argument("--specpilot-venv", type=Path, default=None, help="Host path to SpecPilot venv root (containing venv/bin/python) to mount read-only at /opt/specpilot-venv")
    ap.add_argument("--target-overlay-dir", type=Path, default=None, help="Host dir holding the files a build pins in target_overlay (e.g. FP8 KV scales); sha256-checked")
    ap.add_argument("--enable-radix", action="store_true", help="Enable SpecPilot radix cache (requires --max-mamba-cache-size >= 2*max_running_requests)")
    ap.add_argument("--max-mamba-cache-size", type=int, default=None, help="Override --max-mamba-cache-size when --enable-radix is set")
    ap.add_argument("--stock-fallback-replicas", type=int, default=0, help="Reserve last N replicas as stock vLLM fallback copies (SpecPilot hybrid)")
    ap.add_argument("--env", action="append", default=[], help="Override container env var KEY=VALUE (repeatable)")
    ap.add_argument("--workdir", type=Path, default=Path("./qwen38-repro-work"), help="Working dir for cache/logs/receipt")
    ap.add_argument("--copies", type=int, default=None, help="Override copy count (for partial-node or mock tests)")
    ap.add_argument("--tp", type=int, default=None, help="Override tensor-parallel size per replica (1, 2, 4, or 8; auto-scales copies for 8x1/4x2/2x4/1x8)")
    ap.add_argument("--gpus", default=None, help="GPU indices CSV/cpulist to use (e.g. '7', '4,5', '0-3'; forwarded to pin_plan gpus_spec)")
    ap.add_argument("--max-num-seqs", type=int, default=None, help="Override --max-num-seqs / --max-running-requests (still guarded)")
    ap.add_argument("--max-model-len", type=int, default=None, help="Override --max-model-len / --context-length (default 262144; >= 128)")
    ap.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=None,
        help="Override --gpu-memory-utilization (vLLM; omitted by default to preserve vLLM's 0.9 default KV fraction) or --mem-fraction-static (SpecPilot/SGLang) in (0, 1]",
    )
    ap.add_argument(
        "--max-total-tokens",
        type=int,
        default=None,
        help="Override SpecPilot/SGLang --max-total-tokens KV pool size (0 auto-sizes via --mem-fraction-static, or >= 128)",
    )
    ap.add_argument(
        "--language-model-only",
        action="store_true",
        help="Pass --language-model-only to skip multimodal vision encoder weights and reclaim KV memory",
    )
    ap.add_argument("--kv-cache-dtype", default=None, help="Override SpecPilot/SGLang --kv-cache-dtype (e.g. auto, fp8_e4m3)")
    ap.add_argument("--chunked-prefill-size", type=int, default=None, help="Override SpecPilot/SGLang --chunked-prefill-size (>= 128)")
    ap.add_argument("--mamba-radix-cache-strategy", default=None, help="Override SpecPilot/SGLang --mamba-radix-cache-strategy (e.g. extra_buffer_lazy)")
    ap.add_argument("--schedule-policy", default=None, help="Override SpecPilot/SGLang --schedule-policy (e.g. hrrn, fcfs, lpm)")
    ap.add_argument("--port", type=int, default=None, help="Override router port (default: 8000)")
    ap.add_argument("--base-port", type=int, default=None, help="Override first replica port (default: 8100)")
    ap.add_argument(
        "--router-host",
        default=None,
        help="Override router bind host (default: 127.0.0.1; non-loopback hosts require CLIENT_API_KEY unless --allow-unauthenticated-remote is set)",
    )
    ap.add_argument(
        "--client-api-key-env",
        default=None,
        help="Env var name holding the router client Bearer API key (default: CLIENT_API_KEY; forwarded to router.py)",
    )
    ap.add_argument(
        "--allow-unauthenticated-remote",
        action="store_true",
        help="Explicitly allow a non-loopback --router-host without CLIENT_API_KEY set",
    )
    ap.add_argument(
        "--router-policy",
        choices=("prefix", "least-homes", "least-homes-work", "prefix-work", "round-robin"),
        default=None,
        help="Override router scheduling policy (default: manifest policy)",
    )
    ap.add_argument("--stall-s", type=float, default=None, help="Override router --stall-s hung-stream ejection timeout in seconds (0 disables; default 60 on SpecPilot)")
    ap.add_argument("--router-home-ttl-s", type=float, default=None, help="Override router --home-ttl-s stale-home pruning TTL in seconds (0 disables; default 600 on 4x2 TP=2 builds)")
    ap.add_argument(
        "--router-max-open-per-replica",
        type=int,
        default=None,
        help="Override router --max-open-per-replica per-replica in-flight request cap (0 disables; e.g. 20 on 4x2 TP=2 for clean HTTP 429 + Retry-After under overload)",
    )
    ap.add_argument(
        "--router-work-open-weight",
        type=int,
        default=None,
        help="Override router --work-open-weight cold-placement open-request weight in estimated prefill tokens (>= 0; router default 500)",
    )
    ap.add_argument("--no-pin", action="store_true", help="Disable CPU/NUMA cpuset pinning")
    ap.add_argument("--keep-running", action="store_true", help="Keep serving after verification passes")
    ap.add_argument("--replace-running", action="store_true", help="Stop any fleet recorded in <workdir>/fleet_state.json before starting")
    ap.add_argument("--stop", action="store_true", help="Stop any fleet recorded in <workdir>/fleet_state.json and exit")
    ap.add_argument("--skip-verify", action="store_true", help="Skip post-boot verification suite (live mode)")
    ap.add_argument("--dry-run", action="store_true", help="Validate manifest, pin plan, and print exact commands")
    ap.add_argument("--mock-8xh100", action="store_true", help="With --dry-run: simulate 192-vCPU 2-NUMA 8xH100 host topology")
    ap.add_argument("--mock-gpus", type=int, default=None, help="With --dry-run: synthesize N GPUs on local CPU")
    ap.add_argument("--mock-clean-box", action="store_true", help="CPU rehearsal: mock engines + real vendored router + verify")
    ap.add_argument("--mock-inject-log-line", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--verify-only", action="store_true", help="Verify an already-running router and replicas")
    ap.add_argument("--make-bundle", type=Path, default=None, help="Package clean customer-safe .tar.gz bundle")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    try:
        if a.make_bundle is not None:
            res = make_bundle(a.make_bundle)
            print(json.dumps(res, indent=2))
            return 0

        if a.stop:
            res = stop_recorded_fleet(a.workdir.resolve())
            print(json.dumps(res, indent=2))
            return 0

        vendored_sha = verify_vendored_runtime()
        build_name, spec = load_and_validate_build(
            a.manifest,
            a.build,
            allow_candidate=a.allow_candidate,
            allow_greedy_only=a.allow_greedy_only,
            copies_override=a.copies,
            tp_override=a.tp,
            max_num_seqs_override=a.max_num_seqs,
            max_model_len_override=a.max_model_len,
            gpu_memory_utilization_override=a.gpu_memory_utilization,
            max_total_tokens_override=a.max_total_tokens,
            language_model_only_override=a.language_model_only,
            kv_cache_dtype_override=a.kv_cache_dtype,
            chunked_prefill_size_override=a.chunked_prefill_size,
            mamba_radix_cache_strategy_override=a.mamba_radix_cache_strategy,
            schedule_policy_override=a.schedule_policy,
            port_override=a.port,
            base_port_override=a.base_port,
            router_host_override=a.router_host,
            client_api_key_env_override=a.client_api_key_env,
            allow_unauthenticated_remote=a.allow_unauthenticated_remote,
            router_policy_override=a.router_policy,
            stall_s_override=a.stall_s,
            router_home_ttl_s_override=a.router_home_ttl_s,
            router_max_open_per_replica_override=a.router_max_open_per_replica,
            router_work_open_weight_override=a.router_work_open_weight,
            specpilot_tree=a.specpilot_tree,
            specpilot_venv=a.specpilot_venv,
            enable_radix=a.enable_radix,
            max_mamba_cache_size_override=a.max_mamba_cache_size,
            stock_fallback_replicas=a.stock_fallback_replicas,
            env_overrides=a.env,
        )
        if a.target_overlay_dir is not None and not spec.get("target_overlay"):
            raise ValueError("--target-overlay-dir given but this build pins no target_overlay")

        if a.dry_run:
            plan = build_dry_run_plan(
                build_name,
                spec,
                vendored_sha=vendored_sha,
                workdir=a.workdir,
                weights_dir=a.weights_dir,
                drafter_dir=a.drafter_dir,
                specpilot_tree=a.specpilot_tree,
                specpilot_venv=a.specpilot_venv,
                gpus_spec=a.gpus,
                use_pin=not a.no_pin,
                mock_8xh100=a.mock_8xh100,
                mock_gpus=a.mock_gpus,
                allow_greedy_only=a.allow_greedy_only,
                target_overlay_src=a.target_overlay_dir,
            )
            print(json.dumps(plan, indent=2))
            return 0

        if a.verify_only:
            copies = int(spec["copies"])
            tp = int(spec["tp"])
            norm_gpus, _, gpu_groups = resolve_gpu_selection(a.gpus, copies=copies, tp=tp)
            router_port = int(spec["router"]["port"])
            router_url = _router_probe_url(spec["router"])
            base_port = int(spec["router"]["base_port"])
            replica_ports = [base_port + grp[0] for grp in gpu_groups]
            if router_port in replica_ports:
                raise ValueError(f"router port {router_port} collides with replica ports {replica_ports}")
            replica_urls = [f"http://127.0.0.1:{p}" for p in replica_ports]
            a.workdir.mkdir(parents=True, exist_ok=True)
            ver = run_verification(spec, router_url=router_url, replica_urls=replica_urls, workdir=a.workdir)
            receipt = {
                "schema": "qwen38.repro.receipt.v2",
                "mode": "verify-only",
                "timestamp_utc": utc_now_iso(),
                "build": build_name,
                "gpus": norm_gpus,
                "replica_gpus": gpu_groups,
                "router_url": router_url,
                "replica_urls": replica_urls,
                "vendored_sha256": vendored_sha,
                "verification": ver,
                "ok": bool(ver["ok"]),
            }
            (a.workdir / "repro_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(receipt, indent=2))
            return 0 if receipt["ok"] else 1

        if a.mock_clean_box:
            receipt = run_mock_clean_box(
                build_name,
                spec,
                vendored_sha=vendored_sha,
                workdir=a.workdir,
                gpus_spec=a.gpus,
                keep_running=a.keep_running,
                replace_running=a.replace_running,
                mock_inject_log_line=a.mock_inject_log_line,
            )
            print(json.dumps(receipt, indent=2))
            return 0 if receipt["ok"] else 1

        receipt = run_live(
            build_name,
            spec,
            vendored_sha=vendored_sha,
            source=a.source,
            workdir=a.workdir,
            weights_dir=a.weights_dir,
            drafter_dir=a.drafter_dir,
            weights_url=a.weights_url,
            drafter_url=a.drafter_url,
            specpilot_tree=a.specpilot_tree,
            specpilot_venv=a.specpilot_venv,
            gpus_spec=a.gpus,
            use_pin=not a.no_pin,
            keep_running=a.keep_running,
            replace_running=a.replace_running,
            skip_verify=a.skip_verify,
            allow_greedy_only=a.allow_greedy_only,
            target_overlay_src=a.target_overlay_dir,
        )
        print(json.dumps(receipt, indent=2))
        return 0 if receipt["ok"] else 1
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
