#!/usr/bin/env python3
"""Self-contained clean-box test suite for Qwen3.8-27B-FP8 8xH100 repro harness.

Runs purely on CPU using stdlib + vendored runtime (no Docker, GPUs, or network).
"""
from __future__ import annotations

import errno
import http.server
import io
import json
import os
import random
import signal
import socket
import socketserver
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Callable
from unittest import mock

REPRO_DIR = Path(__file__).resolve().parent
REPRO_SH = REPRO_DIR / "repro.sh"
REPRO_PY = REPRO_DIR / "repro.py"

PINNED_VLLM_034_IMAGE = "vllm/vllm-openai@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1"
PINNED_TARGET_REPO = "Qwen/Qwen3.8-27B-FP8"
PINNED_TARGET_REVISION = "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"
PINNED_REDHAT_DFLASH2_REPO = "RedHatAI/Qwen3.8-27B-speculator.dflash2"
PINNED_REDHAT_DFLASH2_REVISION = "2981a6bd815c90f128ebe1e54eefccd484ded5d2"

sys.dont_write_bytecode = True
if str(REPRO_DIR) not in sys.path:
    sys.path.insert(0, str(REPRO_DIR))

import repro  # noqa: E402


_SYS_RNG = random.SystemRandom()
_USED_PORT_BASES: set[int] = set()


def _find_contiguous_free_ports(count: int) -> int:
    """Find a randomized contiguous block of free TCP ports on 0.0.0.0 and 127.0.0.1."""
    step = count + 5
    candidates = list(range(41000, 59000 - count, step))
    _SYS_RNG.shuffle(candidates)
    for base in candidates:
        if any(abs(base - prev) < step for prev in _USED_PORT_BASES):
            continue
        socks: list[socket.socket] = []
        ok = True
        try:
            for offset in range(count):
                port = base + offset
                # Probe 127.0.0.1 first (and close) so holding 0.0.0.0 does not self-collide.
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_lo:
                    s_lo.bind(("127.0.0.1", port))
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                socks.append(s)
                s.bind(("0.0.0.0", port))
        except OSError:
            ok = False
        finally:
            for s in socks:
                s.close()
        if ok:
            _USED_PORT_BASES.add(base)
            return base
    raise RuntimeError(f"could not find {count} contiguous free ports")


def _is_port_race_failure(proc: subprocess.CompletedProcess[str], workdir: Path | None = None) -> bool:
    if proc.returncode == 0:
        return False
    combined = proc.stderr + "\n" + proc.stdout
    if workdir is not None:
        rlog = workdir / "logs" / "router.log"
        if rlog.is_file():
            combined += "\n" + rlog.read_text(encoding="utf-8", errors="replace")
    return (
        "ports already in use" in combined
        or "Address already in use" in combined
        or "EADDRINUSE" in combined
    )


def _run_repro_with_port_retry(
    make_args: Callable[[int, Path], list[str]],
    port_count: int,
    workdir_root: Path,
    *,
    exe: Path = REPRO_SH,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float = 90.0,
    attempts: int = 4,
) -> tuple[int, Path, subprocess.CompletedProcess[str]]:
    """Run mock clean-box command on fresh randomized ports, retrying on external port races."""
    last_base = 0
    last_wd = workdir_root / "attempt_0"
    last_proc: subprocess.CompletedProcess[str] | None = None
    for idx in range(attempts):
        base = _find_contiguous_free_ports(port_count)
        wd = workdir_root / f"attempt_{idx}"
        proc = _run_repro(make_args(base, wd), exe=exe, cwd=cwd, env=env, timeout=timeout)
        last_base, last_wd, last_proc = base, wd, proc
        if not _is_port_race_failure(proc, wd):
            return base, wd, proc
    assert last_proc is not None
    return last_base, last_wd, last_proc


def _clean_env(tmp_home: Path) -> dict[str, str]:
    """Minimal stripped environment simulating a fresh box."""
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": str(tmp_home),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    if "TZ" in os.environ:
        env["TZ"] = os.environ["TZ"]
    return env


def _run_repro(
    args: list[str],
    *,
    exe: Path = REPRO_SH,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float = 90.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(exe), *args],
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


class ReproTest(unittest.TestCase):
    def test_vendored_runtime_integrity_and_bundle_scan(self) -> None:
        verified = repro.verify_vendored_runtime()
        self.assertEqual(
            sorted(verified.keys()),
            ["affinity.py", "check_copies.py", "common.py", "pin_plan.py", "router.py", "scale.py"],
        )
        self.assertEqual(repro.scan_bundle_files(), [])

        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td) / "repro-bundle.tar.gz"
            p = _run_repro(["--make-bundle", str(bundle)])
            self.assertEqual(p.returncode, 0, p.stderr)
            info = json.loads(p.stdout)
            self.assertTrue(info["ok"])
            self.assertEqual(sorted(info["files"]), sorted(repro.bundle_file_list()))
            self.assertTrue(bundle.is_file())
            with tarfile.open(bundle, "r:gz") as tf:
                names = [m.name for m in tf.getmembers()]
            self.assertIn("qwen38-repro/repro.sh", names)
            self.assertIn("qwen38-repro/best_build.json", names)
            self.assertIn("qwen38-repro/notices/THIRD_PARTY_NOTICES.md", names)
            self.assertIn("qwen38-repro/notices/SHA256SUMS", names)

            # Symlinks anywhere under notices/ must be rejected by bundle_file_list().
            fake_root = Path(td) / "fake_root"
            fake_notices = fake_root / "notices"
            fake_notices.mkdir(parents=True)
            (fake_notices / "THIRD_PARTY_NOTICES.md").write_text("ok\n", encoding="utf-8")
            (fake_notices / "SHA256SUMS").write_text("ok\n", encoding="utf-8")
            (fake_notices / "outside.txt").write_text("target\n", encoding="utf-8")
            (fake_notices / "link.txt").symlink_to(fake_notices / "outside.txt")
            with self.assertRaisesRegex(RuntimeError, "symlink"):
                repro.bundle_file_list(fake_root)

    def test_dry_run_v1_current_and_v1_rollback(self) -> None:
        # Frozen V1 default build: vLLM 0.34.0 + RedHatAI DFlash2 (k=4) BF16-KV 4x2 TP=2,
        # least-homes sticky router (balance=12, max_open_per_replica=0 uncapped, stall_s=0).
        manifest = json.loads((REPRO_DIR / "best_build.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["default_build"], "v1-sp-4x2-fp8kv-u164")
        cur_entry = manifest["builds"]["v1-current"]
        vllm_dflash_entry = manifest["builds"]["v1-vllm-tp2-dflash2"]
        self.assertEqual(cur_entry, vllm_dflash_entry)
        for mkey, entry in (("v1-current", cur_entry), ("v1-vllm-tp2-dflash2", vllm_dflash_entry)):
            self.assertNotIn("promoted", entry["description"].lower(), mkey)
            self.assertNotIn("provisional", entry["description"].lower(), mkey)
            self.assertIn("frozen v1 default", entry["description"].lower(), mkey)
            self.assertEqual(entry["image"], PINNED_VLLM_034_IMAGE, mkey)
            self.assertEqual(entry["model_repo"], PINNED_TARGET_REPO, mkey)
            self.assertEqual(entry["model_revision"], PINNED_TARGET_REVISION, mkey)
            self.assertEqual(entry["drafter_repo"], PINNED_REDHAT_DFLASH2_REPO, mkey)
            self.assertEqual(entry["drafter_revision"], PINNED_REDHAT_DFLASH2_REVISION, mkey)
            self.assertEqual(
                entry["vllm_speculative_config"],
                {"method": "dflash", "num_speculative_tokens": 4},
                mkey,
            )
            self.assertTrue(entry["enable_prefix_caching"], mkey)
            self.assertIsNone(entry["gpu_memory_utilization"], mkey)
            self.assertEqual(entry["max_model_len"], 262144, mkey)
            self.assertTrue(entry["trust_remote_code"], mkey)
            self.assertTrue(entry["sampling_verified"], mkey)
            self.assertEqual(entry["copies"], 4, mkey)
            self.assertEqual(entry["tp"], 2, mkey)
            self.assertEqual(entry["max_num_seqs"], 256, mkey)
            self.assertIsNone(entry.get("kv_cache_dtype"), mkey)
            self.assertFalse(
                any(
                    a == "--kv-cache-dtype" or a.startswith("--kv-cache-dtype=")
                    for a in entry.get("extra_engine_args", [])
                ),
                f"{mkey}: BF16-KV invariant violated in extra_engine_args",
            )
            self.assertEqual(entry["router"]["host"], "127.0.0.1", mkey)
            self.assertEqual(entry["router"]["policy"], "least-homes", mkey)
            self.assertEqual(entry["router"]["balance"], 12, mkey)
            self.assertEqual(entry["router"]["max_open_per_replica"], 0, mkey)
            self.assertEqual(entry["router"]["stall_s"], 0, mkey)
            self.assertEqual(entry["router"]["ready_timeout"], 10, mkey)
            self.assertEqual(entry["verify"]["health_timeout_s"], 1500, mkey)

        for build_name in ("v1-current", "v1-vllm-tp2-dflash2"):
            args = ["--build", build_name, "--dry-run", "--mock-8xh100"]
            p = _run_repro(args)
            self.assertEqual(p.returncode, 0, p.stderr)
            plan = json.loads(p.stdout)
            self.assertEqual(plan["schema"], "qwen38.repro.plan.v2")
            self.assertTrue(plan["ok"])
            self.assertEqual(plan["status"], "v1-default")
            self.assertEqual(plan["engine"], "vllm")
            self.assertEqual(plan["layout"], "4x2")
            self.assertEqual(plan["tp"], 2)
            self.assertEqual(plan["max_num_seqs"], 256)
            self.assertEqual(plan["max_model_len"], 262144)
            self.assertEqual(plan["boot_waves"], [[0, 1, 2, 3]])
            self.assertEqual(plan["image"], PINNED_VLLM_034_IMAGE)
            self.assertEqual(plan["model_repo"], PINNED_TARGET_REPO)
            self.assertEqual(plan["model_revision"], PINNED_TARGET_REVISION)
            self.assertEqual(plan["drafter_repo"], PINNED_REDHAT_DFLASH2_REPO)
            self.assertEqual(plan["drafter_revision"], PINNED_REDHAT_DFLASH2_REVISION)
            self.assertEqual(len(plan["docker_commands"]), 4)
            rcmd = plan["router_command"]
            self.assertEqual(rcmd[rcmd.index("--policy") + 1], "least-homes")
            self.assertEqual(rcmd[rcmd.index("--ready-timeout") + 1], "10")
            self.assertEqual(rcmd[rcmd.index("--balance") + 1], "12")
            self.assertNotIn("--max-open-per-replica", rcmd)
            self.assertNotIn("--stall-s", rcmd)
            for cmd, expected_gpus in zip(plan["docker_commands"], ["0,1", "2,3", "4,5", "6,7"]):
                self.assertEqual(cmd[cmd.index("--gpus") + 1], f'"device={expected_gpus}"')
                self.assertTrue(any(a.startswith("--cpuset-cpus=") for a in cmd))
                self.assertFalse(any("CUDA_VISIBLE_DEVICES" in a for a in cmd))
                self.assertIn(PINNED_VLLM_034_IMAGE, cmd)
                self.assertIn(f"/models/current/snapshots/{PINNED_TARGET_REVISION}", cmd)
                self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "2")
                self.assertEqual(cmd[cmd.index("--max-num-seqs") + 1], "256")
                self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "262144")
                self.assertIsNone(plan["gpu_memory_utilization"])
                self.assertFalse(
                    any(a == "--gpu-memory-utilization" or a.startswith("--gpu-memory-utilization=") for a in cmd),
                    f"default vLLM build must omit --gpu-memory-utilization: {cmd}",
                )
                self.assertEqual(cmd[cmd.index("--allowed-media-domains") + 1], "none.invalid")
                self.assertIn("VLLM_USAGE_STATS_DISABLED=1", cmd)
                self.assertIn("HF_DATASETS_OFFLINE=1", cmd)
                self.assertIn("--enable-prefix-caching", cmd)
                self.assertNotIn("--no-enable-prefix-caching", cmd)
                self.assertIn("--trust-remote-code", cmd)
                self.assertFalse(
                    any(a == "--kv-cache-dtype" or a.startswith("--kv-cache-dtype=") for a in cmd),
                    f"BF16-KV invariant violated in docker_cmd: {cmd}",
                )
                self.assertIn("--speculative-config", cmd)
                sc = json.loads(cmd[cmd.index("--speculative-config") + 1])
                self.assertEqual(
                    sc,
                    {
                        "method": "dflash",
                        "model": f"/models/drafter/snapshots/{PINNED_REDHAT_DFLASH2_REVISION}",
                        "num_speculative_tokens": 4,
                    },
                )
                self.assertEqual(cmd[cmd.index("--mamba-ssm-cache-dtype") + 1], "float32")
                self.assertIn("--enable-prompt-tokens-details", cmd)
                self.assertEqual(cmd[cmd.index("--reasoning-parser") + 1], "qwen3")
                self.assertIn("--enable-auto-tool-choice", cmd)
                self.assertEqual(cmd[cmd.index("--tool-call-parser") + 1], "qwen3_coder")

        # Emergency rollback: stock vLLM 0.34.0 8x1 TP=1 without drafter.
        p_rb = _run_repro(["--build", "v1-rollback", "--dry-run", "--mock-8xh100"])
        self.assertEqual(p_rb.returncode, 0, p_rb.stderr)
        rb_plan = json.loads(p_rb.stdout)
        self.assertEqual(rb_plan["schema"], "qwen38.repro.plan.v2")
        self.assertTrue(rb_plan["ok"])
        self.assertEqual(rb_plan["status"], "verified-rollback-baseline")
        self.assertEqual(rb_plan["engine"], "vllm")
        self.assertEqual(rb_plan["layout"], "8x1")
        self.assertEqual(rb_plan["tp"], 1)
        self.assertEqual(rb_plan["max_num_seqs"], 256)
        self.assertEqual(rb_plan["max_model_len"], 262144)
        self.assertEqual(rb_plan["boot_waves"], [[0, 1, 2, 3, 4, 5, 6, 7]])
        self.assertIsNone(rb_plan["drafter_repo"])
        self.assertEqual(rb_plan["image"], PINNED_VLLM_034_IMAGE)
        self.assertEqual(rb_plan["model_repo"], PINNED_TARGET_REPO)
        self.assertEqual(rb_plan["model_revision"], PINNED_TARGET_REVISION)
        self.assertEqual(len(rb_plan["docker_commands"]), 8)
        rb_rcmd = rb_plan["router_command"]
        self.assertEqual(rb_rcmd[rb_rcmd.index("--policy") + 1], "prefix")
        self.assertEqual(rb_rcmd[rb_rcmd.index("--balance") + 1], "8")
        self.assertEqual(rb_rcmd[rb_rcmd.index("--ready-timeout") + 1], "10")
        self.assertNotIn("--max-open-per-replica", rb_rcmd)
        for i, cmd in enumerate(rb_plan["docker_commands"]):
            self.assertEqual(cmd[cmd.index("--gpus") + 1], f"device={i}")
            self.assertTrue(any(a.startswith("--cpuset-cpus=") for a in cmd))
            self.assertFalse(any("CUDA_VISIBLE_DEVICES" in a for a in cmd))
            self.assertIn(PINNED_VLLM_034_IMAGE, cmd)
            self.assertIn(f"/models/current/snapshots/{PINNED_TARGET_REVISION}", cmd)
            self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "1")
            self.assertEqual(cmd[cmd.index("--max-num-seqs") + 1], "256")
            self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "262144")
            self.assertIsNone(rb_plan["gpu_memory_utilization"])
            self.assertFalse(
                any(a == "--gpu-memory-utilization" or a.startswith("--gpu-memory-utilization=") for a in cmd),
                f"v1-rollback must omit --gpu-memory-utilization by default: {cmd}",
            )
            self.assertEqual(cmd[cmd.index("--allowed-media-domains") + 1], "none.invalid")
            self.assertIn("VLLM_USAGE_STATS_DISABLED=1", cmd)
            self.assertIn("HF_DATASETS_OFFLINE=1", cmd)
            self.assertIn("--enable-prefix-caching", cmd)
            self.assertNotIn("--no-enable-prefix-caching", cmd)
            self.assertFalse(
                any(a == "--kv-cache-dtype" or a.startswith("--kv-cache-dtype=") for a in cmd),
                f"v1-rollback BF16-KV invariant violated: {cmd}",
            )
            self.assertNotIn("--speculative-config", cmd)

    def test_dry_run_specpilot_dflash2_and_dspark(self) -> None:
        expectations = [
            ("v1-specpilot-dflash2", "DFLASH", "z-lab/Qwen3.8-27B-DFlash2"),
            ("v1-specpilot-dspark", "DSPARK", "RadixArk/Qwen3.8-27B-DSpark"),
        ]
        for build_name, algo, drafter_repo in expectations:
            with self.subTest(build=build_name):
                p = _run_repro(["--build", build_name, "--dry-run", "--mock-8xh100"])
                self.assertEqual(p.returncode, 0, p.stderr)
                plan = json.loads(p.stdout)
                self.assertTrue(plan["ok"])
                self.assertEqual(plan["engine"], "specpilot")
                self.assertEqual(plan["status"], "v1-specpilot")
                self.assertEqual(plan["drafter_repo"], drafter_repo)
                self.assertEqual(len(plan["drafter_revision"]), 40)
                self.assertEqual(plan["boot_waves"], [[0], [1, 2, 3, 4, 5, 6, 7]])
                self.assertEqual(plan["replica_roles"], ["specpilot"] * 8)
                self.assertEqual(len(plan["docker_commands"]), 8)
                rcmd = plan["router_command"]
                self.assertEqual(rcmd[rcmd.index("--ready-timeout") + 1], "7")
                for i, cmd in enumerate(plan["docker_commands"]):
                    self.assertEqual(cmd[cmd.index("--gpus") + 1], f"device={i}")
                    self.assertIn("SPECPILOT_K001_SAMPLE=1", cmd)
                    self.assertFalse(any(a.startswith("SGLANG_HEALTH_CHECK_TIMEOUT=") for a in cmd))
                    self.assertNotIn("--disable-radix-cache", cmd)
                    self.assertNotIn("--max-total-tokens", cmd)
                    self.assertEqual(cmd[cmd.index("--max-mamba-cache-size") + 1], "64")
                    self.assertIn("--enable-metrics", cmd)
                    self.assertIn("--reasoning-parser", cmd)
                    self.assertIn("qwen3", cmd)
                    self.assertIn("--tool-call-parser", cmd)
                    self.assertIn("qwen3_coder", cmd)
                    self.assertIn("--linear-attn-decode-backend=triton", cmd)
                    self.assertIn("--speculative-algorithm", cmd)
                    self.assertIn(algo, cmd)
                    self.assertTrue(any(f"gpu{i}/sglang/jit" in a for a in cmd))
                    self.assertTrue(any("shared/triton" in a for a in cmd))
                    self.assertTrue(any("shared/inductor" in a for a in cmd))
                    self.assertTrue(any("shared/deep_gemm" in a for a in cmd))
                    self.assertFalse(any("CUDA_VISIBLE_DEVICES" in a for a in cmd))
        manifest = json.loads((REPRO_DIR / "best_build.json").read_text(encoding="utf-8"))
        self.assertIn("license_note", manifest["builds"]["v1-specpilot-dspark"])
        for bname, bspec in manifest["builds"].items():
            with self.subTest(reasoning_and_tool_parser_build=bname):
                extra = bspec.get("extra_engine_args") or []
                self.assertIn("--reasoning-parser", extra)
                self.assertIn("qwen3", extra)
                self.assertIn("--tool-call-parser", extra)
                self.assertIn("qwen3_coder", extra)
                if bspec.get("engine") == "vllm":
                    self.assertIn("--enable-auto-tool-choice", extra)
                self.assertGreaterEqual(int(bspec["max_model_len"]), 262144)

    def test_dry_run_specpilot_hybrid_stock_fallback(self) -> None:
        # 1. Synced vendored runtime/router.py supports --stock-replicas, so hybrid dry-run succeeds.
        p = _run_repro(
            [
                "--build",
                "v1-specpilot-dflash2",
                "--stock-fallback-replicas",
                "1",
                "--dry-run",
                "--mock-8xh100",
            ]
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        plan_doc = json.loads(p.stdout)
        rcmd_live = plan_doc["router_command"]
        self.assertIn("--stock-replicas", rcmd_live)
        self.assertEqual(len(rcmd_live[rcmd_live.index("--replicas") + 1].split(",")), 7)
        self.assertEqual(len(rcmd_live[rcmd_live.index("--stock-replicas") + 1].split(",")), 1)
        self.assertIn("--stall-s", rcmd_live)
        self.assertEqual(rcmd_live[rcmd_live.index("--stall-s") + 1], "60")

        # 2. A router.py WITHOUT --stock-replicas must still fail closed.
        with tempfile.TemporaryDirectory() as td_no:
            rt_no = Path(td_no)
            (rt_no / "router.py").write_text("# legacy router without split routing\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "--stock-replicas"):
                repro.load_and_validate_build(
                    REPRO_DIR / "best_build.json",
                    "v1-specpilot-dflash2",
                    stock_fallback_replicas=1,
                    runtime_dir=rt_no,
                )

        # 3. --max-model-len overrides propagate to stock fallback replicas too.
        _, spec = repro.load_and_validate_build(
            REPRO_DIR / "best_build.json",
            "v1-specpilot-dflash2",
            max_model_len_override=65536,
            stock_fallback_replicas=1,
        )
        self.assertEqual(spec["stock_fallback_replicas"], 1)
        self.assertEqual(spec["max_model_len"], 65536)
        self.assertEqual(spec["_fallback_spec"]["max_model_len"], 65536)
        role_fb, fb_spec = repro.replica_spec_for_index(spec, 7)
        self.assertEqual(role_fb, "stock-fallback")
        self.assertEqual(fb_spec["max_model_len"], 65536)
        topo = repro.pin_plan.discover_topology(mock_8xh100=True)
        plan = repro.pin_plan.build_pin_plan(
            topo,
            layout=str(spec["layout"]),
            base_port=int(spec["router"]["base_port"]),
            router_port=int(spec["router"]["port"]),
            port_by_gpu=True,
        )
        fb_cmd = repro.build_engine_container_cmd(
            fb_spec,
            plan["servers"][7],
            replica_idx=7,
            container_name="q38-fb-7",
            weights_host_dir=Path("/tmp/w"),
        )
        self.assertEqual(fb_cmd[fb_cmd.index("--max-model-len") + 1], "65536")
        urls = [f"http://127.0.0.1:{30000 + i}" for i in range(8)]
        rcmd = repro.build_router_cmd(spec, urls)
        r_idx = rcmd.index("--replicas")
        s_idx = rcmd.index("--stock-replicas")
        self.assertEqual(rcmd[r_idx + 1], ",".join(urls[:7]))
        self.assertEqual(rcmd[s_idx + 1], urls[7])

    def test_guards_mamba_k001_radix_tree_and_candidate(self) -> None:
        # 1. Mamba cache block limit guard on TP=1 stock rollback (max_num_seqs_limit: 862).
        p = _run_repro(["--build", "v1-rollback", "--dry-run", "--mock-8xh100", "--max-num-seqs", "1024"])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("max_num_seqs", p.stderr)

        # 2. SPECPILOT_K001_SAMPLE=0 refused without --allow-greedy-only.
        p = _run_repro(
            [
                "--build",
                "v1-specpilot-dflash2",
                "--env",
                "SPECPILOT_K001_SAMPLE=0",
                "--dry-run",
                "--mock-8xh100",
            ]
        )
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("SPECPILOT_K001_SAMPLE=1", p.stderr)

        # Allowed only when explicitly opting into --allow-greedy-only.
        p = _run_repro(
            [
                "--build",
                "v1-specpilot-dflash2",
                "--env",
                "SPECPILOT_K001_SAMPLE=0",
                "--allow-greedy-only",
                "--dry-run",
                "--mock-8xh100",
            ]
        )
        self.assertEqual(p.returncode, 0, p.stderr)

        # 3. --specpilot-tree validation (missing required modules vs valid overlay).
        with tempfile.TemporaryDirectory() as td:
            empty_tree = Path(td) / "empty_sp"
            empty_tree.mkdir()
            p = _run_repro(
                [
                    "--build",
                    "v1-specpilot-dflash2",
                    "--specpilot-tree",
                    str(empty_tree),
                    "--dry-run",
                    "--mock-8xh100",
                ]
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("specpilot_k001_sample.py", p.stderr)

            # Flat overlay must be rejected (engine imports sglang.srt.speculative.*)
            flat_tree = Path(td) / "flat_sp"
            flat_tree.mkdir()
            (flat_tree / "specpilot_k001_sample.py").write_text("# overlay\n", encoding="utf-8")
            (flat_tree / "specpilot_api_guard.py").write_text("# guard\n", encoding="utf-8")
            p = _run_repro(
                [
                    "--build",
                    "v1-specpilot-dflash2",
                    "--specpilot-tree",
                    str(flat_tree),
                    "--dry-run",
                    "--mock-8xh100",
                ]
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("flat overlays are not imported", p.stderr)

            # Repo-root layout without python/sglang/__init__.py must be rejected (namespace shadowing)
            repo_tree = Path(td) / "repo_sp"
            repo_mod = repo_tree / "python" / "sglang" / "srt" / "speculative"
            repo_mod.mkdir(parents=True)
            (repo_mod / "specpilot_k001_sample.py").write_text("# k001\n", encoding="utf-8")
            (repo_mod / "specpilot_api_guard.py").write_text("# guard\n", encoding="utf-8")
            p = _run_repro(
                [
                    "--build",
                    "v1-specpilot-dflash2",
                    "--specpilot-tree",
                    str(repo_tree),
                    "--dry-run",
                    "--mock-8xh100",
                ]
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("sglang/__init__.py", p.stderr)

            # Full repo-root layout without lab/ -> /opt/specpilot/python
            (repo_tree / "python" / "sglang" / "__init__.py").write_text("", encoding="utf-8")
            p = _run_repro(
                [
                    "--build",
                    "v1-specpilot-dflash2",
                    "--specpilot-tree",
                    str(repo_tree),
                    "--dry-run",
                    "--mock-8xh100",
                ]
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            cmd0 = json.loads(p.stdout)["docker_commands"][0]
            self.assertIn(f"{repo_tree.resolve()}:/opt/specpilot:ro", cmd0)
            self.assertIn("PYTHONPATH=/opt/specpilot/python", cmd0)

            # Repo-root layout with lab/ + existing PYTHONPATH override preserved
            (repo_tree / "lab").mkdir()
            p = _run_repro(
                [
                    "--build",
                    "v1-specpilot-dflash2",
                    "--specpilot-tree",
                    str(repo_tree),
                    "--env",
                    "PYTHONPATH=/extra/site",
                    "--dry-run",
                    "--mock-8xh100",
                ]
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            cmd0 = json.loads(p.stdout)["docker_commands"][0]
            self.assertIn("PYTHONPATH=/opt/specpilot/python:/opt/specpilot/lab:/extra/site", cmd0)

            # python/ subdir layout -> /opt/specpilot
            py_tree = repo_tree / "python"
            p = _run_repro(
                [
                    "--build",
                    "v1-specpilot-dflash2",
                    "--specpilot-tree",
                    str(py_tree),
                    "--dry-run",
                    "--mock-8xh100",
                ]
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            cmd0 = json.loads(p.stdout)["docker_commands"][0]
            self.assertIn("PYTHONPATH=/opt/specpilot", cmd0)

        # 4. --enable-radix requires max_mamba_cache_size >= 2 * max_running_requests.
        p = _run_repro(
            [
                "--build",
                "v1-specpilot-dflash2",
                "--enable-radix",
                "--max-mamba-cache-size",
                "32",
                "--dry-run",
                "--mock-8xh100",
            ]
        )
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("max_mamba_cache_size", p.stderr)

        p = _run_repro(
            [
                "--build",
                "v1-specpilot-dflash2",
                "--enable-radix",
                "--max-mamba-cache-size",
                "128",
                "--dry-run",
                "--mock-8xh100",
            ]
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        cmd0 = json.loads(p.stdout)["docker_commands"][0]
        self.assertNotIn("--disable-radix-cache", cmd0)
        self.assertIn("--max-mamba-cache-size", cmd0)
        self.assertIn("128", cmd0)

        # 4b. SGLANG_HEALTH_CHECK_TIMEOUT must be a strict integer >= 20.
        for bad_hct in ("6", "19", "25.5", "nan", "inf", "1_000", ""):
            p = _run_repro(
                [
                    "--build",
                    "v1-specpilot-dflash2",
                    "--env",
                    f"SGLANG_HEALTH_CHECK_TIMEOUT={bad_hct}",
                    "--dry-run",
                    "--mock-8xh100",
                ]
            )
            self.assertNotEqual(p.returncode, 0, f"expected refusal for {bad_hct!r}")
            self.assertIn("SGLANG_HEALTH_CHECK_TIMEOUT", p.stderr)

        for good_hct in ("20", "30"):
            p = _run_repro(
                [
                    "--build",
                    "v1-specpilot-dflash2",
                    "--env",
                    f"SGLANG_HEALTH_CHECK_TIMEOUT={good_hct}",
                    "--dry-run",
                    "--mock-8xh100",
                ]
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn(f"SGLANG_HEALTH_CHECK_TIMEOUT={good_hct}", json.loads(p.stdout)["docker_commands"][0])

        # 5. Candidate build refused without --allow-candidate.
        p = _run_repro(["--build", "v1-vllm035-candidate", "--dry-run", "--mock-8xh100"])
        self.assertNotEqual(p.returncode, 0)
        p = _run_repro(["--build", "v1-vllm035-candidate", "--allow-candidate", "--dry-run", "--mock-8xh100"])
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_http_tarball_staging_stdlib_only(self) -> None:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            cfg = b'{"model_type": "qwen3_next"}\n'
            info = tarfile.TarInfo(name="weights/config.json")
            info.size = len(cfg)
            tf.addfile(info, io.BytesIO(cfg))
        tar_bytes = buf.getvalue()

        class TarHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "application/gzip")
                self.send_header("Content-Length", str(len(tar_bytes)))
                self.end_headers()
                self.wfile.write(tar_bytes)

        class Reusable(socketserver.TCPServer):
            allow_reuse_address = True

        httpd = Reusable(("127.0.0.1", 0), TarHandler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                workdir = Path(td) / "work_rb"
                _, rb_spec = repro.load_and_validate_build(repro.DEFAULT_MANIFEST, "v1-rollback")
                target_dir, drafter_dir = repro.stage_weights(
                    rb_spec,
                    source="http",
                    workdir=workdir,
                    weights_dir=None,
                    drafter_dir=None,
                    weights_url=f"http://127.0.0.1:{port}/model.tar.gz",
                    drafter_url=None,
                )
                self.assertIsNone(drafter_dir)
                self.assertTrue((target_dir / "config.json").is_file())

                workdir_cur = Path(td) / "work_cur"
                _, cur_spec = repro.load_and_validate_build(repro.DEFAULT_MANIFEST, "v1-current")
                cur_target, cur_drafter = repro.stage_weights(
                    cur_spec,
                    source="http",
                    workdir=workdir_cur,
                    weights_dir=None,
                    drafter_dir=None,
                    weights_url=f"http://127.0.0.1:{port}/model.tar.gz",
                    drafter_url=f"http://127.0.0.1:{port}/drafter.tar.gz",
                )
                self.assertIsNotNone(cur_drafter)
                self.assertTrue((cur_target / "config.json").is_file())
                self.assertTrue((cur_drafter / "config.json").is_file())
        finally:
            httpd.shutdown()
            httpd.server_close()
            t.join(timeout=2.0)

    def test_clean_bundle_mock_clean_box_8copies_stock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            bundle = td_p / "bundle.tar.gz"
            unpack = td_p / "clean_box"
            clean_home = td_p / "home"
            workdir_root = td_p / "work"
            unpack.mkdir()
            clean_home.mkdir()

            p = _run_repro(["--make-bundle", str(bundle)])
            self.assertEqual(p.returncode, 0, p.stderr)
            with tarfile.open(bundle, "r:gz") as tf:
                tf.extractall(unpack, filter="data")

            extracted_sh = unpack / "qwen38-repro" / "repro.sh"
            self.assertTrue(extracted_sh.is_file())

            _, _, run = _run_repro_with_port_retry(
                lambda base, wd: [
                    "--build",
                    "v1-current",
                    "--mock-clean-box",
                    "--workdir",
                    str(wd),
                    "--port",
                    str(base),
                    "--base-port",
                    str(base + 1),
                ],
                9,
                workdir_root,
                exe=extracted_sh,
                cwd=unpack,
                env=_clean_env(clean_home),
            )
            self.assertEqual(run.returncode, 0, f"stdout={run.stdout}\nstderr={run.stderr}")
            receipt = json.loads(run.stdout)
            self.assertEqual(receipt["schema"], "qwen38.repro.receipt.v2")
            self.assertTrue(receipt["ok"])
            self.assertEqual(receipt["build"], "v1-current")
            self.assertEqual(receipt["layout"], "4x2")
            self.assertEqual(receipt["tp"], 2)
            self.assertEqual(receipt["boot_waves"], [[0, 1, 2, 3]])
            ver = receipt["verification"]
            self.assertTrue(ver["models"]["ok"])
            self.assertTrue(ver["greedy_multiturn"]["ok"])
            self.assertTrue(ver["sampled_sse"]["ok"])
            self.assertTrue(ver["check_copies"]["ok"])
            self.assertTrue(ver["router_stats"]["ok"])
            self.assertEqual(ver["router_stats"]["policy"], "least-homes")
            self.assertEqual(ver["router_stats"]["max_open_per_replica"], 0)
            self.assertGreater(ver["router_stats"]["picks_by_score"], 0)
            self.assertEqual(ver["router_stats"]["truncated_streams"], 0)
            self.assertTrue(ver["forbidden_logs"]["ok"])

    def test_clean_bundle_mock_clean_box_specpilot_wave_boot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            bundle = td_p / "bundle.tar.gz"
            unpack = td_p / "clean_box"
            clean_home = td_p / "home"
            workdir_root = td_p / "work"
            unpack.mkdir()
            clean_home.mkdir()

            p = _run_repro(["--make-bundle", str(bundle)])
            self.assertEqual(p.returncode, 0, p.stderr)
            with tarfile.open(bundle, "r:gz") as tf:
                tf.extractall(unpack, filter="data")

            extracted_sh = unpack / "qwen38-repro" / "repro.sh"
            _, _, run = _run_repro_with_port_retry(
                lambda base, wd: [
                    "--build",
                    "v1-specpilot-dflash2",
                    "--mock-clean-box",
                    "--copies",
                    "4",
                    "--workdir",
                    str(wd),
                    "--port",
                    str(base),
                    "--base-port",
                    str(base + 1),
                ],
                5,
                workdir_root,
                exe=extracted_sh,
                cwd=unpack,
                env=_clean_env(clean_home),
            )
            self.assertEqual(run.returncode, 0, f"stdout={run.stdout}\nstderr={run.stderr}")
            receipt = json.loads(run.stdout)
            self.assertTrue(receipt["ok"])
            self.assertEqual(receipt["engine"], "specpilot")
            self.assertEqual(receipt["boot_waves"], [[0], [1, 2, 3]])
            wts = receipt["wave_boot_timestamps"]
            self.assertEqual(len(wts), 2)
            self.assertLessEqual(wts[0]["ready_monotonic"], wts[1]["started_monotonic"])
            # boot_total_s covers every wave plus the router wait, so it is at least the wave span and boot_ready_s.
            wave_span = wts[-1]["ready_monotonic"] - wts[0]["started_monotonic"]
            self.assertGreaterEqual(receipt["boot_total_s"], round(wave_span, 3) - 0.002)
            self.assertGreaterEqual(receipt["boot_total_s"], receipt["boot_ready_s"] - 0.002)
            self.assertTrue(receipt["verification"]["check_copies"]["ok"])
            self.assertTrue(receipt["verification"]["forbidden_logs"]["ok"])

    def test_forbidden_log_greedy_fallback_fails_verification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, _, run = _run_repro_with_port_retry(
                lambda base, wd: [
                    "--build",
                    "v1-specpilot-dflash2",
                    "--mock-clean-box",
                    "--copies",
                    "2",
                    "--workdir",
                    str(wd),
                    "--port",
                    str(base),
                    "--base-port",
                    str(base + 1),
                    "--mock-inject-log-line",
                    "WARN: falling back to greedy argmax verification",
                ],
                3,
                Path(td) / "work",
            )
            self.assertEqual(run.returncode, 1, f"stdout={run.stdout}\nstderr={run.stderr}")
            receipt = json.loads(run.stdout)
            self.assertFalse(receipt["ok"])
            self.assertFalse(receipt["verification"]["forbidden_logs"]["ok"])
            self.assertGreaterEqual(len(receipt["verification"]["forbidden_logs"]["hits"]), 1)

    def test_port_collision_refused_and_replace_running_live_rollback(self) -> None:
        # 1. Port collision pre-bind refusal.
        router_port = 0
        replica_base = 0
        blocker: socket.socket | None = None
        for _ in range(4):
            base = _find_contiguous_free_ports(4)
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", base))
                sock.listen(1)
                router_port = base
                replica_base = base + 1
                blocker = sock
                break
            except OSError:
                sock.close()
        assert blocker is not None
        try:
            with tempfile.TemporaryDirectory() as td:
                p = _run_repro(
                    [
                        "--mock-clean-box",
                        "--copies",
                        "2",
                        "--workdir",
                        str(Path(td) / "work"),
                        "--port",
                        str(router_port),
                        "--base-port",
                        str(replica_base),
                    ]
                )
                self.assertNotEqual(p.returncode, 0)
                self.assertIn("already in use", p.stderr)
        finally:
            blocker.close()

        # 2. Live rollback via --replace-running stops a serving fleet quickly (no zombie stall)
        #    and boots v1-rollback cleanly on the same ports & workdir.
        with tempfile.TemporaryDirectory() as td:
            for attempt in range(4):
                base = _find_contiguous_free_ports(3)
                router_port = base
                replica_base = base + 1
                workdir = Path(td) / f"live_work_{attempt}"
                proc1 = subprocess.Popen(
                    [
                        str(REPRO_SH),
                        "--build",
                        "v1-specpilot-dflash2",
                        "--mock-clean-box",
                        "--copies",
                        "2",
                        "--keep-running",
                        "--workdir",
                        str(workdir),
                        "--port",
                        str(router_port),
                        "--base-port",
                        str(replica_base),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                try:
                    assert proc1.stdout is not None
                    ready_line = proc1.stdout.readline()
                    if not ready_line:
                        err = proc1.stderr.read() if proc1.stderr else ""
                        rlog = (
                            (workdir / "logs" / "router.log").read_text(encoding="utf-8", errors="replace")
                            if (workdir / "logs" / "router.log").is_file()
                            else ""
                        )
                        if attempt < 3 and (
                            "ports already in use" in err
                            or "Address already in use" in rlog
                            or "EADDRINUSE" in rlog
                        ):
                            continue
                        self.fail(f"proc1 exited early: stderr={err} router_log={rlog}")
                    ready_doc = json.loads(ready_line)
                    self.assertTrue(ready_doc["ready"])
                    self.assertEqual(ready_doc["build"], "v1-specpilot-dflash2")
                    self.assertTrue((workdir / "fleet_state.json").is_file())
                    old_state = json.loads((workdir / "fleet_state.json").read_text(encoding="utf-8"))
                    old_router_pid = int(old_state["router_pid"])

                    # Execute rollback with --replace-running on the SAME ports & workdir.
                    t0 = time.monotonic()
                    p2 = _run_repro(
                        [
                            "--build",
                            "v1-rollback",
                            "--mock-clean-box",
                            "--copies",
                            "2",
                            "--replace-running",
                            "--workdir",
                            str(workdir),
                            "--port",
                            str(router_port),
                            "--base-port",
                            str(replica_base),
                        ]
                    )
                    elapsed_s = time.monotonic() - t0
                    self.assertEqual(p2.returncode, 0, f"stdout={p2.stdout}\nstderr={p2.stderr}")
                    self.assertLess(elapsed_s, 12.0, f"--replace-running stalled ({elapsed_s:.2f}s)")
                    receipt2 = json.loads(p2.stdout)
                    self.assertTrue(receipt2["ok"])
                    self.assertEqual(receipt2["build"], "v1-rollback")
                    self.assertEqual(receipt2["engine"], "vllm")
                    proc1.wait(timeout=15.0)
                    self.assertIsNotNone(proc1.poll())
                    self.assertFalse(repro._pid_alive(old_router_pid))
                    for port in (router_port, replica_base, replica_base + 1):
                        self.assertTrue(repro.check_port_free(port), f"port {port} still busy")
                    break
                finally:
                    if proc1.poll() is None:
                        proc1.terminate()
                        try:
                            proc1.wait(timeout=5.0)
                        except subprocess.TimeoutExpired:
                            proc1.kill()
                    if proc1.stdout is not None:
                        proc1.stdout.close()
                    if proc1.stderr is not None:
                        proc1.stderr.close()

    def test_fleet_stop_leaves_no_live_procs_or_ports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for attempt in range(4):
                base = _find_contiguous_free_ports(4)
                workdir = Path(td) / f"stop_work_{attempt}"
                proc = subprocess.Popen(
                    [
                        str(REPRO_SH),
                        "--build",
                        "v1-current",
                        "--mock-clean-box",
                        "--copies",
                        "2",
                        "--keep-running",
                        "--workdir",
                        str(workdir),
                        "--port",
                        str(base),
                        "--base-port",
                        str(base + 1),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                try:
                    assert proc.stdout is not None
                    ready_line = proc.stdout.readline()
                    if not ready_line:
                        err = proc.stderr.read() if proc.stderr else ""
                        rlog = (
                            (workdir / "logs" / "router.log").read_text(encoding="utf-8", errors="replace")
                            if (workdir / "logs" / "router.log").is_file()
                            else ""
                        )
                        if attempt < 3 and (
                            "ports already in use" in err
                            or "Address already in use" in rlog
                            or "EADDRINUSE" in rlog
                        ):
                            continue
                        self.fail(f"keep-running proc exited early: stderr={err} router_log={rlog}")
                    state_path = workdir / "fleet_state.json"
                    self.assertTrue(state_path.is_file())
                    state = json.loads(state_path.read_text(encoding="utf-8"))
                    router_pid = int(state["router_pid"])
                    self.assertTrue(repro._pid_alive(router_pid))

                    t0 = time.monotonic()
                    stop_res = _run_repro(["--stop", "--workdir", str(workdir)])
                    elapsed_s = time.monotonic() - t0
                    self.assertEqual(stop_res.returncode, 0, f"stdout={stop_res.stdout}\nstderr={stop_res.stderr}")
                    self.assertLess(elapsed_s, 10.0, f"--stop stalled ({elapsed_s:.2f}s)")
                    stop_doc = json.loads(stop_res.stdout)
                    self.assertTrue(stop_doc["ok"])
                    self.assertTrue(stop_doc["stopped"])
                    self.assertFalse(state_path.exists())
                    self.assertFalse(repro._pid_alive(router_pid))
                    proc.wait(timeout=10.0)
                    self.assertIsNotNone(proc.poll())
                    for port in (base, base + 1, base + 3):
                        self.assertTrue(repro.check_port_free(port), f"port {port} leaked after --stop")
                    break
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=5.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                    if proc.stdout is not None:
                        proc.stdout.close()
                    if proc.stderr is not None:
                        proc.stderr.close()

    def test_http_post_sse_reasoning_content_only(self) -> None:
        sse_body = (
            'data: {"choices":[{"index":0,"delta":{"reasoning_content":"Step 1: "},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"index":0,"delta":{"reasoning_content":"check cache."},"finish_reason":"length"}]}\n\n'
            "data: [DONE]\n\n"
        ).encode("utf-8")

        class SSEHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                if n > 0:
                    self.rfile.read(n)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse_body)))
                self.end_headers()
                self.wfile.write(sse_body)

        class Reusable(socketserver.TCPServer):
            allow_reuse_address = True

        httpd = Reusable(("127.0.0.1", 0), SSEHandler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            res = repro.http_post_sse(f"http://127.0.0.1:{port}/v1/chat/completions", {"stream": True})
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["text"], "")
            self.assertEqual(res["reasoning_text"], "Step 1: check cache.")
            self.assertEqual(res["finish_reason"], "length")
            self.assertTrue(res["saw_done"])
        finally:
            httpd.shutdown()
            httpd.server_close()
            t.join(timeout=2.0)

    def test_specpilot_cpath_venv_and_max_model_len(self) -> None:
        expected_cpath = (
            "CPATH=/opt/specpilot-venv/venv/lib/python3.11/site-packages/nvidia/cu13/include:"
            "/opt/specpilot-venv/venv/lib/python3.11/site-packages/nvidia/cudnn/include"
        )
        for build_name in ("v1-specpilot-dflash2", "v1-specpilot-dspark"):
            p = _run_repro(["--build", build_name, "--dry-run", "--mock-8xh100"])
            self.assertEqual(p.returncode, 0, p.stderr)
            plan = json.loads(p.stdout)
            self.assertEqual(plan["max_model_len"], 262144)
            cmd0 = plan["docker_commands"][0]
            self.assertIn(expected_cpath, cmd0)
            ctx_idx = cmd0.index("--context-length")
            self.assertEqual(cmd0[ctx_idx + 1], "262144")

        # --env CPATH override + --max-model-len 10240 replay parity
        p = _run_repro(
            [
                "--build",
                "v1-specpilot-dflash2",
                "--max-model-len",
                "10240",
                "--env",
                "CPATH=/custom/include",
                "--dry-run",
                "--mock-8xh100",
            ]
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        plan = json.loads(p.stdout)
        self.assertEqual(plan["max_model_len"], 10240)
        cmd0 = plan["docker_commands"][0]
        self.assertIn("CPATH=/custom/include", cmd0)
        self.assertEqual(cmd0[cmd0.index("--context-length") + 1], "10240")

        # v1-current default 262144 + override 10240 + invalid <128 refused
        p = _run_repro(["--build", "v1-current", "--dry-run", "--mock-8xh100"])
        self.assertEqual(p.returncode, 0, p.stderr)
        plan = json.loads(p.stdout)
        self.assertEqual(plan["max_model_len"], 262144)
        cmd0 = plan["docker_commands"][0]
        self.assertEqual(cmd0[cmd0.index("--max-model-len") + 1], "262144")

        p = _run_repro(["--build", "v1-current", "--max-model-len", "64", "--dry-run", "--mock-8xh100"])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn(">= 128", p.stderr)

        with tempfile.TemporaryDirectory() as td:
            bad_venv = Path(td) / "bad_venv"
            bad_venv.mkdir()
            p = _run_repro(
                [
                    "--build",
                    "v1-specpilot-dflash2",
                    "--specpilot-venv",
                    str(bad_venv),
                    "--dry-run",
                    "--mock-8xh100",
                ]
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("venv/bin/python", p.stderr)

            good_venv = Path(td) / "good_venv"
            (good_venv / "venv" / "bin").mkdir(parents=True)
            (good_venv / "venv" / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")

            # Non-specpilot build refuses --specpilot-venv
            p = _run_repro(
                [
                    "--build",
                    "v1-current",
                    "--specpilot-venv",
                    str(good_venv),
                    "--dry-run",
                    "--mock-8xh100",
                ]
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("only supported with specpilot", p.stderr)

            # Valid --specpilot-venv mounts /opt/specpilot-venv:ro, overrides entrypoint and env defaults
            p = _run_repro(
                [
                    "--build",
                    "v1-specpilot-dspark",
                    "--specpilot-venv",
                    str(good_venv),
                    "--env",
                    "LD_LIBRARY_PATH=/custom/lib",
                    "--dry-run",
                    "--mock-8xh100",
                ]
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            cmd0 = json.loads(p.stdout)["docker_commands"][0]
            self.assertIn(f"{good_venv.resolve()}:/opt/specpilot-venv:ro", cmd0)
            ep_idx = cmd0.index("--entrypoint")
            self.assertEqual(cmd0[ep_idx + 1], "/opt/specpilot-venv/venv/bin/python")
            self.assertIn("VIRTUAL_ENV=/opt/specpilot-venv/venv", cmd0)
            self.assertIn("CUDA_HOME=/usr/local/cuda", cmd0)
            self.assertIn("PYTHONNOUSERSITE=1", cmd0)
            self.assertIn("LD_LIBRARY_PATH=/custom/lib", cmd0)
            self.assertIn(expected_cpath, cmd0)

    def test_vendored_router_prompt_text_and_tie_spread(self) -> None:
        import importlib.util

        router_path = REPRO_DIR / "runtime" / "router.py"
        spec = importlib.util.spec_from_file_location("vendored_router_test", router_path)
        assert spec is not None and spec.loader is not None
        router_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(router_mod)

        # Non-dict item in messages must not raise AttributeError
        txt = router_mod.prompt_text({"messages": [{"role": "user", "content": "hi"}, "raw-entry"]})
        self.assertIn("raw-entry", txt)

        # Equal-score fresh prompts spread across replicas via round-robin
        rt = router_mod.Router(
            ["http://127.0.0.1:9100", "http://127.0.0.1:9101", "http://127.0.0.1:9102"],
            policy="prefix",
            balance=8,
            block=16,
            min_match=2,
        )
        for rep in rt.reps:
            rep.ready = True
        picked = []
        for i in range(6):
            r, _, _, _ = rt.pick_with_work({"prompt": f"unique-prompt-{i}"})
            assert r is not None
            picked.append(r.url)
            r.open -= 1
        self.assertEqual(len(set(picked)), 3)
        self.assertEqual(picked[:3], picked[3:])

    def test_tp_layout_and_max_total_tokens(self) -> None:
        # 4x2 SpecPilot layout via --tp 2: 4 replicas, --tp-size 2, stride-2 ports 8100/8102/8104/8106
        p = _run_repro(["--build", "v1-specpilot-dflash2", "--tp", "2", "--dry-run", "--mock-8xh100"])
        self.assertEqual(p.returncode, 0, p.stderr)
        plan = json.loads(p.stdout)
        self.assertEqual(plan["layout"], "4x2")
        self.assertEqual(plan["tp"], 2)
        self.assertEqual(len(plan["docker_commands"]), 4)
        self.assertEqual(
            plan["replica_urls"],
            [
                "http://127.0.0.1:8100",
                "http://127.0.0.1:8102",
                "http://127.0.0.1:8104",
                "http://127.0.0.1:8106",
            ],
        )
        for idx, (cmd, srv, expected_gpus) in enumerate(
            zip(plan["docker_commands"], plan["pin_plan"]["servers"], ["0,1", "2,3", "4,5", "6,7"])
        ):
            self.assertEqual(cmd[cmd.index("--tp-size") + 1], "2")
            self.assertEqual(cmd[cmd.index("--gpus") + 1], f'"device={expected_gpus}"')
            self.assertEqual(
                srv["docker_pin_args"][srv["docker_pin_args"].index("--gpus") + 1],
                f'"device={expected_gpus}"',
            )
            self.assertEqual(cmd[cmd.index("--port") + 1], str(8100 + idx * 2))

        # --no-pin --tp 2 also quotes multi-GPU --gpus value; --no-pin --tp 1 keeps unquoted device=0
        p = _run_repro(
            ["--build", "v1-specpilot-dflash2", "--tp", "2", "--no-pin", "--dry-run", "--mock-8xh100"]
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        nopin_plan = json.loads(p.stdout)
        for cmd, expected_gpus in zip(nopin_plan["docker_commands"], ["0,1", "2,3", "4,5", "6,7"]):
            self.assertEqual(cmd[cmd.index("--gpus") + 1], f'"device={expected_gpus}"')

        p = _run_repro(["--build", "v1-rollback", "--no-pin", "--dry-run", "--mock-8xh100"])
        self.assertEqual(p.returncode, 0, p.stderr)
        for i, cmd in enumerate(json.loads(p.stdout)["docker_commands"]):
            self.assertEqual(cmd[cmd.index("--gpus") + 1], f"device={i}")

        p = _run_repro(["--build", "v1-current", "--no-pin", "--dry-run", "--mock-8xh100"])
        self.assertEqual(p.returncode, 0, p.stderr)
        for cmd, expected_gpus in zip(json.loads(p.stdout)["docker_commands"], ["0,1", "2,3", "4,5", "6,7"]):
            self.assertEqual(cmd[cmd.index("--gpus") + 1], f'"device={expected_gpus}"')

        # 2x4 and 1x8 vLLM layouts via --tp 4 and --tp 8
        p = _run_repro(["--build", "v1-current", "--tp", "4", "--dry-run", "--mock-8xh100"])
        self.assertEqual(p.returncode, 0, p.stderr)
        plan = json.loads(p.stdout)
        self.assertEqual(plan["layout"], "2x4")
        self.assertEqual(plan["tp"], 4)
        self.assertEqual(len(plan["docker_commands"]), 2)
        self.assertEqual(plan["replica_urls"], ["http://127.0.0.1:8100", "http://127.0.0.1:8104"])
        for cmd, expected_gpus in zip(plan["docker_commands"], ["0,1,2,3", "4,5,6,7"]):
            self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "4")
            self.assertEqual(cmd[cmd.index("--gpus") + 1], f'"device={expected_gpus}"')

        p = _run_repro(["--build", "v1-current", "--tp", "8", "--dry-run", "--mock-8xh100"])
        self.assertEqual(p.returncode, 0, p.stderr)
        plan = json.loads(p.stdout)
        self.assertEqual(plan["layout"], "1x8")
        self.assertEqual(plan["tp"], 8)
        self.assertEqual(len(plan["docker_commands"]), 1)
        self.assertEqual(plan["replica_urls"], ["http://127.0.0.1:8100"])
        self.assertEqual(
            plan["docker_commands"][0][plan["docker_commands"][0].index("--tensor-parallel-size") + 1],
            "8",
        )
        self.assertEqual(
            plan["docker_commands"][0][plan["docker_commands"][0].index("--gpus") + 1],
            '"device=0,1,2,3,4,5,6,7"',
        )

        # Explicit --copies combined with --tp 2
        p = _run_repro(
            ["--build", "v1-current", "--tp", "2", "--copies", "2", "--dry-run", "--mock-8xh100"]
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        plan = json.loads(p.stdout)
        self.assertEqual(plan["layout"], "2x2")
        self.assertEqual(len(plan["docker_commands"]), 2)

        # _quote_docker_pin_args is idempotent and handles legacy unquoted multi-GPU args,
        # including inside build_engine_container_cmd(use_pin=True) when a server_plan carries unquoted args.
        self.assertEqual(
            repro._quote_docker_pin_args(["--gpus", "device=0,1"]),
            ["--gpus", '"device=0,1"'],
        )
        self.assertEqual(
            repro._quote_docker_pin_args(["--gpus", '"device=0,1"']),
            ["--gpus", '"device=0,1"'],
        )
        self.assertEqual(
            repro._quote_docker_pin_args(["--gpus", "device=0"]),
            ["--gpus", "device=0"],
        )
        _, tp2_spec = repro.load_and_validate_build(
            REPRO_DIR / "best_build.json",
            "v1-current",
            tp_override=2,
            copies_override=1,
        )
        unquoted_srv = {
            "port": 8100,
            "cuda_visible_devices": "0,1",
            "docker_pin_args": ["--cpuset-cpus=0-3", "--cpuset-mems=0", "--gpus", "device=0,1"],
            "docker_env": {"OMP_NUM_THREADS": "4"},
        }
        pinned_cmd = repro.build_engine_container_cmd(
            tp2_spec,
            unquoted_srv,
            replica_idx=0,
            container_name="qwen38-repro-m5-test",
            weights_host_dir=Path("/tmp/weights"),
            drafter_host_dir=Path("/tmp/drafter"),
            use_pin=True,
        )
        self.assertEqual(pinned_cmd[pinned_cmd.index("--gpus") + 1], '"device=0,1"')

        # Invalid --tp values refused
        for bad_tp in ("0", "3", "16"):
            p = _run_repro(["--build", "v1-current", "--tp", bad_tp, "--dry-run", "--mock-8xh100"])
            self.assertNotEqual(p.returncode, 0, bad_tp)

        # --tp propagates to --stock-fallback-replicas when router supports --stock-replicas
        with tempfile.TemporaryDirectory() as td:
            rt_dir = Path(td)
            (rt_dir / "router.py").write_text("# supports --stock-replicas\n", encoding="utf-8")
            _, spec = repro.load_and_validate_build(
                REPRO_DIR / "best_build.json",
                "v1-specpilot-dflash2",
                tp_override=2,
                stock_fallback_replicas=1,
                runtime_dir=rt_dir,
            )
            self.assertEqual(spec["tp"], 2)
            self.assertEqual(spec["copies"], 4)
            self.assertEqual(spec["layout"], "4x2")
            self.assertEqual(spec["_fallback_spec"]["tp"], 2)
            self.assertEqual(spec["_fallback_spec"]["copies"], 1)
            self.assertEqual(spec["_fallback_spec"]["layout"], "1x2")

        # --tp 2 --copies 2 end-to-end mock clean-box verifies port stride base_port + i*tp
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            clean_home = td_p / "home"
            workdir_root = td_p / "work"
            clean_home.mkdir()
            base, _, run = _run_repro_with_port_retry(
                lambda b, wd: [
                    "--build",
                    "v1-current",
                    "--tp",
                    "2",
                    "--copies",
                    "2",
                    "--mock-clean-box",
                    "--workdir",
                    str(wd),
                    "--port",
                    str(b),
                    "--base-port",
                    str(b + 1),
                ],
                6,
                workdir_root,
                env=_clean_env(clean_home),
            )
            self.assertEqual(run.returncode, 0, f"stdout={run.stdout}\nstderr={run.stderr}")
            receipt = json.loads(run.stdout)
            self.assertTrue(receipt["ok"])
            self.assertEqual(receipt["layout"], "2x2")
            self.assertEqual(receipt["tp"], 2)
            self.assertIsNone(receipt["max_total_tokens"])
            self.assertEqual(
                receipt["replica_urls"],
                [f"http://127.0.0.1:{base + 1}", f"http://127.0.0.1:{base + 3}"],
            )

        # --max-total-tokens accepted on specpilot and sglang, refused on vllm and <128
        p = _run_repro(
            [
                "--build",
                "v1-specpilot-dflash2",
                "--max-total-tokens",
                "262144",
                "--dry-run",
                "--mock-8xh100",
            ]
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        plan = json.loads(p.stdout)
        self.assertEqual(plan["max_total_tokens"], 262144)
        cmd0 = plan["docker_commands"][0]
        self.assertEqual(cmd0[cmd0.index("--max-total-tokens") + 1], "262144")

        p = _run_repro(
            [
                "--build",
                "v1-sglang100-candidate",
                "--allow-candidate",
                "--max-total-tokens",
                "262144",
                "--dry-run",
                "--mock-8xh100",
            ]
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        cmd0 = json.loads(p.stdout)["docker_commands"][0]
        self.assertEqual(cmd0[cmd0.index("--max-total-tokens") + 1], "262144")

        p = _run_repro(
            ["--build", "v1-current", "--max-total-tokens", "262144", "--dry-run", "--mock-8xh100"]
        )
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("specpilot", p.stderr)

        p = _run_repro(
            [
                "--build",
                "v1-specpilot-dflash2",
                "--max-total-tokens",
                "64",
                "--dry-run",
                "--mock-8xh100",
            ]
        )
        self.assertNotEqual(p.returncode, 0)
        self.assertIn(">= 128", p.stderr)

    def test_gpus_selection_ports_and_verify_only(self) -> None:
        # 1. --help advertises --gpus
        hp = _run_repro(["--help"])
        self.assertEqual(hp.returncode, 0, hp.stderr)
        self.assertIn("--gpus", hp.stdout)

        # 2. 1-GPU non-0 selection with --no-pin (always checks --mock-8xh100 and auto-scaled mock_gpus=8;
        # also checks live-host topology when the test host exposes >= 4 CPUs)
        avail_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        extras: list[list[str]] = [["--mock-8xh100"]]
        if avail_cpus >= 4:
            extras.insert(0, [])
        for extra in extras:
            p = _run_repro(
                [
                    "--build",
                    "v1-current",
                    "--copies",
                    "1",
                    "--tp",
                    "1",
                    "--gpus",
                    "7",
                    "--no-pin",
                    "--port",
                    "18800",
                    "--base-port",
                    "18900",
                    "--dry-run",
                    *extra,
                ]
            )
            self.assertEqual(p.returncode, 0, f"extra={extra} stderr={p.stderr}")
            plan = json.loads(p.stdout)
            self.assertEqual(plan["gpus"], "7")
            self.assertEqual(plan["replica_gpus"], [[7]])
            self.assertEqual(plan["replica_urls"], ["http://127.0.0.1:18907"])
            self.assertEqual(plan["pin_plan"]["servers"][0]["gpus"], [7])
            self.assertEqual(plan["pin_plan"]["servers"][0]["port"], 18907)
            cmd0 = plan["docker_commands"][0]
            self.assertEqual(cmd0[cmd0.index("--gpus") + 1], "device=7")
            self.assertEqual(cmd0[cmd0.index("--port") + 1], "18907")
            self.assertNotIn("device=0", cmd0)

        # Verify build_dry_run_plan auto-scales topo_mock_gpus to max(selected_gpus)+1 even on 1-CPU hosts
        _, spec_g7 = repro.load_and_validate_build(
            REPRO_DIR / "best_build.json",
            "v1-current",
            copies_override=1,
            tp_override=1,
            port_override=18800,
            base_port_override=18900,
        )
        seen_topo_calls: list[dict[str, Any]] = []
        real_discover = repro.pin_plan.discover_topology

        def _fake_discover(*, mock_8xh100: bool = False, mock_gpus: int | None = None) -> dict[str, Any]:
            seen_topo_calls.append({"mock_8xh100": mock_8xh100, "mock_gpus": mock_gpus})
            return real_discover(mock_8xh100=True)

        with mock.patch.object(repro.pin_plan, "discover_topology", side_effect=_fake_discover):
            auto_plan = repro.build_dry_run_plan(
                "v1-current",
                spec_g7,
                vendored_sha={},
                workdir=Path("/tmp/repro-g7-auto"),
                weights_dir=None,
                drafter_dir=None,
                specpilot_tree=None,
                specpilot_venv=None,
                gpus_spec="7",
                use_pin=False,
                mock_8xh100=False,
                mock_gpus=None,
                allow_greedy_only=False,
            )
        self.assertEqual(seen_topo_calls, [{"mock_8xh100": False, "mock_gpus": 8}])
        self.assertEqual(auto_plan["replica_gpus"], [[7]])
        self.assertEqual(auto_plan["replica_urls"], ["http://127.0.0.1:18907"])

        # 3. 1-GPU non-0 selection with pinning assigns NUMA node 1 for GPU 7 on 8xH100
        p = _run_repro(
            [
                "--build",
                "v1-current",
                "--copies",
                "1",
                "--tp",
                "1",
                "--gpus",
                "7",
                "--dry-run",
                "--mock-8xh100",
            ]
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        plan = json.loads(p.stdout)
        self.assertEqual(plan["replica_urls"], ["http://127.0.0.1:8107"])
        self.assertEqual(plan["pin_plan"]["servers"][0]["numa_nodes"], [1])
        cmd0 = plan["docker_commands"][0]
        self.assertEqual(cmd0[cmd0.index("--gpus") + 1], "device=7")
        self.assertIn("--cpuset-mems=1", cmd0)

        # 4. Multi-GPU CSV and cpulist ranges (pinned + --no-pin) emit Docker CSV-quoted --gpus and port=base+grp[0]
        for extra in ([], ["--no-pin"]):
            p = _run_repro(
                [
                    "--build",
                    "v1-specpilot-dflash2",
                    "--copies",
                    "1",
                    "--tp",
                    "2",
                    "--gpus",
                    "6,7",
                    "--dry-run",
                    "--mock-8xh100",
                    *extra,
                ]
            )
            self.assertEqual(p.returncode, 0, f"extra={extra} stderr={p.stderr}")
            plan = json.loads(p.stdout)
            self.assertEqual(plan["replica_gpus"], [[6, 7]])
            self.assertEqual(plan["replica_urls"], ["http://127.0.0.1:8106"])
            cmd0 = plan["docker_commands"][0]
            self.assertEqual(cmd0[cmd0.index("--gpus") + 1], '"device=6,7"')
            self.assertEqual(cmd0[cmd0.index("--port") + 1], "8106")

        p = _run_repro(
            [
                "--build",
                "v1-current",
                "--copies",
                "2",
                "--tp",
                "2",
                "--gpus",
                "4-7",
                "--dry-run",
                "--mock-8xh100",
            ]
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        plan = json.loads(p.stdout)
        self.assertEqual(plan["replica_gpus"], [[4, 5], [6, 7]])
        self.assertEqual(plan["replica_urls"], ["http://127.0.0.1:8104", "http://127.0.0.1:8106"])
        self.assertEqual(plan["docker_commands"][0][plan["docker_commands"][0].index("--gpus") + 1], '"device=4,5"')
        self.assertEqual(plan["docker_commands"][1][plan["docker_commands"][1].index("--gpus") + 1], '"device=6,7"')

        # 5. Invalid --gpus values, insufficient count, out-of-range GPU, and router port collision fail cleanly
        bad_cases = [
            ["--copies", "1", "--tp", "1", "--gpus", "", "--dry-run", "--mock-8xh100"],
            ["--copies", "1", "--tp", "1", "--gpus", "   ", "--dry-run", "--mock-8xh100"],
            ["--copies", "1", "--tp", "1", "--gpus", "N/A", "--dry-run", "--mock-8xh100"],
            ["--copies", "1", "--tp", "1", "--gpus", "1,", "--dry-run", "--mock-8xh100"],
            ["--copies", "1", "--tp", "1", "--gpus", "abc", "--dry-run", "--mock-8xh100"],
            ["--copies", "1", "--tp", "1", "--gpus", "5-2", "--dry-run", "--mock-8xh100"],
            ["--copies", "1", "--tp", "1", "--gpus", "-1", "--dry-run", "--mock-8xh100"],
            ["--copies", "2", "--tp", "1", "--gpus", "7", "--dry-run", "--mock-8xh100"],
            ["--copies", "1", "--tp", "1", "--gpus", "7", "--dry-run", "--mock-gpus", "4"],
            ["--copies", "1", "--tp", "1", "--gpus", "7", "--port", "8107", "--base-port", "8100", "--dry-run", "--mock-8xh100"],
        ]
        for args in bad_cases:
            p = _run_repro(["--build", "v1-current", *args])
            self.assertNotEqual(p.returncode, 0, f"expected failure for {args}")

        # 5b. --verify-only refuses router/replica port collision with exit code 2
        p_col = _run_repro(
            [
                "--build",
                "v1-current",
                "--verify-only",
                "--copies",
                "1",
                "--tp",
                "1",
                "--gpus",
                "7",
                "--base-port",
                "18900",
                "--port",
                "18907",
            ]
        )
        self.assertEqual(p_col.returncode, 2, p_col.stderr)
        self.assertIn("collides", p_col.stderr)

        # 6. End-to-end --mock-clean-box + --verify-only with --copies 1 --tp 1 --gpus 7
        with tempfile.TemporaryDirectory() as td:
            for attempt in range(4):
                base = _find_contiguous_free_ports(10)
                router_port = base
                base_port = base + 1
                expected_replica_port = base_port + 7
                workdir = Path(td) / f"gpu7_work_{attempt}"
                verify_workdir = Path(td) / f"gpu7_verify_{attempt}"
                proc = subprocess.Popen(
                    [
                        str(REPRO_SH),
                        "--build",
                        "v1-current",
                        "--mock-clean-box",
                        "--copies",
                        "1",
                        "--tp",
                        "1",
                        "--gpus",
                        "7",
                        "--keep-running",
                        "--workdir",
                        str(workdir),
                        "--port",
                        str(router_port),
                        "--base-port",
                        str(base_port),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                try:
                    assert proc.stdout is not None
                    ready_line = proc.stdout.readline()
                    if not ready_line:
                        err = proc.stderr.read() if proc.stderr else ""
                        if attempt < 3 and ("already in use" in err or "EADDRINUSE" in err):
                            continue
                        self.fail(f"gpu7 mock clean-box exited early: {err}")
                    ready_doc = json.loads(ready_line)
                    self.assertTrue(ready_doc["ready"])
                    receipt = json.loads((workdir / "repro_receipt.json").read_text(encoding="utf-8"))
                    self.assertTrue(receipt["ok"])
                    self.assertEqual(receipt["gpus"], "7")
                    self.assertEqual(receipt["replica_gpus"], [[7]])
                    self.assertEqual(receipt["replica_urls"], [f"http://127.0.0.1:{expected_replica_port}"])

                    ver_res = _run_repro(
                        [
                            "--build",
                            "v1-current",
                            "--verify-only",
                            "--copies",
                            "1",
                            "--tp",
                            "1",
                            "--gpus",
                            "7",
                            "--workdir",
                            str(verify_workdir),
                            "--port",
                            str(router_port),
                            "--base-port",
                            str(base_port),
                        ]
                    )
                    self.assertEqual(ver_res.returncode, 0, f"stdout={ver_res.stdout}\nstderr={ver_res.stderr}")
                    ver_doc = json.loads(ver_res.stdout)
                    self.assertTrue(ver_doc["ok"])
                    self.assertEqual(ver_doc["gpus"], "7")
                    self.assertEqual(ver_doc["replica_gpus"], [[7]])
                    self.assertEqual(ver_doc["replica_urls"], [f"http://127.0.0.1:{expected_replica_port}"])

                    stop_res = _run_repro(["--stop", "--workdir", str(workdir)])
                    self.assertEqual(stop_res.returncode, 0, stop_res.stderr)
                    proc.wait(timeout=10.0)
                    break
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=5.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                    if proc.stdout is not None:
                        proc.stdout.close()
                    if proc.stderr is not None:
                        proc.stderr.close()

    def test_run_live_forwards_gpus_spec(self) -> None:
        _, spec = repro.load_and_validate_build(
            REPRO_DIR / "best_build.json",
            "v1-current",
            copies_override=1,
            tp_override=1,
            port_override=18800,
            base_port_override=18900,
        )
        seen_pin_kwargs: list[dict[str, Any]] = []
        seen_popen_cmds: list[list[str]] = []
        real_build_pin_plan = repro.pin_plan.build_pin_plan
        mock_topo = repro.pin_plan.discover_topology(mock_8xh100=True)

        def _wrapped_pin_plan(topo: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
            seen_pin_kwargs.append(dict(kwargs))
            return real_build_pin_plan(topo, **kwargs)

        class _FakeProc:
            def __init__(self, pid: int) -> None:
                self.pid = pid
                self.returncode: int | None = None

            def poll(self) -> int | None:
                return self.returncode

            def wait(self, timeout: float | None = None) -> int:
                self.returncode = 0
                return 0

        def _fake_popen(cmd: list[str], **_kwargs: Any) -> _FakeProc:
            seen_popen_cmds.append(list(cmd))
            return _FakeProc(90000 + len(seen_popen_cmds))

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            wd = td_p / "work"
            staged = td_p / "weights"
            staged_drafter = td_p / "drafter"
            staged.mkdir()
            staged_drafter.mkdir()
            (staged / "config.json").write_text("{}\n", encoding="utf-8")
            (staged_drafter / "config.json").write_text("{}\n", encoding="utf-8")
            with (
                mock.patch.object(repro.pin_plan, "discover_topology", return_value=mock_topo),
                mock.patch.object(repro.pin_plan, "build_pin_plan", side_effect=_wrapped_pin_plan),
                mock.patch.object(repro, "preflight_live", return_value={"ok": True}),
                mock.patch.object(repro, "ensure_docker_image", return_value=None),
                mock.patch.object(repro, "stage_weights", return_value=(staged, staged_drafter)),
                mock.patch.object(repro, "wait_replicas_ready", return_value=None),
                mock.patch.object(repro, "wait_ready", return_value=0.1),
                mock.patch.object(repro, "terminate_process_group", return_value=None),
                mock.patch.object(repro.subprocess, "Popen", side_effect=_fake_popen),
                mock.patch.object(repro.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)),
            ):
                receipt = repro.run_live(
                    "v1-current",
                    spec,
                    vendored_sha={},
                    source="local",
                    workdir=wd,
                    weights_dir=staged,
                    drafter_dir=staged_drafter,
                    weights_url=None,
                    drafter_url=None,
                    specpilot_tree=None,
                    specpilot_venv=None,
                    gpus_spec="7",
                    use_pin=False,
                    keep_running=False,
                    replace_running=False,
                    skip_verify=True,
                    allow_greedy_only=False,
                )
        self.assertEqual(len(seen_pin_kwargs), 1)
        self.assertEqual(seen_pin_kwargs[0].get("gpus_spec"), "7")
        self.assertGreaterEqual(len(seen_popen_cmds), 2)
        docker_cmd = seen_popen_cmds[0]
        self.assertEqual(docker_cmd[docker_cmd.index("--gpus") + 1], "device=7")
        self.assertNotIn("device=0", docker_cmd)
        self.assertEqual(docker_cmd[docker_cmd.index("--port") + 1], "18907")
        self.assertEqual(receipt["gpus"], "7")
        self.assertEqual(receipt["replica_gpus"], [[7]])
        self.assertEqual(receipt["replica_urls"], ["http://127.0.0.1:18907"])

    def test_hf_snapshot_mounts_flat_view_fallback_and_sglang_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            workdir = root / "work"
            workdir.mkdir()

            # A. Standard Hugging Face hub snapshot layout (models--Org--Demo/snapshots/<rev> -> ../../blobs/*)
            # Must mount repo root so relative ../../blobs/* symlinks resolve inside Docker with ZERO hardlinks.
            rev = "a" * 40
            drev = "b" * 40
            repo_root = root / "hf" / "hub" / "models--Org--Demo"
            blobs = repo_root / "blobs"
            snap = repo_root / "snapshots" / rev
            (snap / "sub").mkdir(parents=True)
            blobs.mkdir(parents=True)
            blob_cfg = blobs / "blob_cfg"
            blob_wt = blobs / "blob_wt"
            blob_tok = blobs / "blob_tok"
            blob_cfg.write_text('{"model_type": "demo"}\n', encoding="utf-8")
            blob_wt.write_bytes(b"weights-bytes")
            blob_tok.write_text('{"vocab": 1}\n', encoding="utf-8")
            os.symlink("../../blobs/blob_cfg", snap / "config.json")
            os.symlink("../../blobs/blob_wt", snap / "model.safetensors")
            os.symlink("../../../blobs/blob_tok", snap / "sub" / "tokenizer.json")

            drafter_repo = root / "hf" / "hub" / "models--Org--Drafter"
            (drafter_repo / "blobs").mkdir(parents=True)
            drafter_snap = drafter_repo / "snapshots" / drev
            drafter_snap.mkdir(parents=True)
            (drafter_repo / "blobs" / "dcfg").write_text('{"model_type": "draft"}\n', encoding="utf-8")
            os.symlink("../../blobs/dcfg", drafter_snap / "config.json")

            # Prove HF hub snapshot succeeds even when os.link fails with EPERM (fs.protected_hardlinks=1)
            with mock.patch.object(os, "link", side_effect=PermissionError(errno.EPERM, "protected hardlinks")):
                staged_target = repro._stage_one_repo(
                    label="target",
                    repo="Org/Demo",
                    rev=rev,
                    image="img@sha256:" + "0" * 64,
                    source="local",
                    workdir=workdir,
                    local_dir=snap,
                    http_url=None,
                )
                staged_drafter = repro._stage_one_repo(
                    label="drafter",
                    repo="Org/Drafter",
                    rev=drev,
                    image="img@sha256:" + "0" * 64,
                    source="local",
                    workdir=workdir,
                    local_dir=drafter_snap,
                    http_url=None,
                )
            self.assertEqual(staged_target, snap.resolve())
            self.assertEqual(staged_drafter, drafter_snap.resolve())

            srv = {
                "port": 8101,
                "cuda_visible_devices": "1",
                "docker_pin_args": ["--gpus", "device=1"],
                "docker_env": {},
            }
            _, vllm_spec = repro.load_and_validate_build(
                REPRO_DIR / "best_build.json", "v1-current", copies_override=1, tp_override=1
            )
            vllm_cmd = repro.build_engine_container_cmd(
                vllm_spec,
                srv,
                replica_idx=0,
                container_name="qwen38-hf-vllm",
                weights_host_dir=staged_target,
                drafter_host_dir=staged_drafter,
                use_pin=False,
            )
            self.assertIn(f"{repo_root.resolve()}:/models/current:ro", vllm_cmd)
            self.assertIn(f"{drafter_repo.resolve()}:/models/drafter:ro", vllm_cmd)
            self.assertEqual(vllm_cmd[vllm_cmd.index("serve") + 1], f"/models/current/snapshots/{rev}")
            sc_hf = json.loads(vllm_cmd[vllm_cmd.index("--speculative-config") + 1])
            self.assertEqual(sc_hf["model"], f"/models/drafter/snapshots/{drev}")

            cache_root = workdir / "cache"
            repro._prepare_cache_dirs(cache_root, 2)
            self.assertTrue((cache_root / "gpu0" / "sglang" / "cache").is_dir())
            self.assertTrue((cache_root / "gpu1" / "sglang" / "cache").is_dir())

            _, sp_spec = repro.load_and_validate_build(
                REPRO_DIR / "best_build.json", "v1-specpilot-dflash2", copies_override=1, tp_override=1
            )
            sp_cmd = repro.build_engine_container_cmd(
                sp_spec,
                srv,
                replica_idx=0,
                container_name="qwen38-hf-sp",
                weights_host_dir=staged_target,
                drafter_host_dir=staged_drafter,
                cache_root=cache_root,
                use_pin=False,
            )
            self.assertIn(f"{repo_root.resolve()}:/models/target:ro", sp_cmd)
            self.assertIn(f"{drafter_repo.resolve()}:/models/drafter:ro", sp_cmd)
            self.assertEqual(sp_cmd[sp_cmd.index("--model-path") + 1], f"/models/target/snapshots/{rev}")
            self.assertEqual(
                sp_cmd[sp_cmd.index("--speculative-draft-model-path") + 1],
                f"/models/drafter/snapshots/{drev}",
            )
            self.assertIn(f"{cache_root / 'gpu0' / 'sglang' / 'cache'}:/cache/sglang/cache", sp_cmd)
            self.assertIn("SGLANG_CACHE_DIR=/cache/sglang/cache", sp_cmd)

            _, sg_spec = repro.load_and_validate_build(
                REPRO_DIR / "best_build.json",
                "v1-sglang100-candidate",
                allow_candidate=True,
                copies_override=1,
                tp_override=1,
            )
            sg_cmd = repro.build_engine_container_cmd(
                sg_spec,
                srv,
                replica_idx=0,
                container_name="qwen38-hf-sg",
                weights_host_dir=staged_target,
                use_pin=False,
            )
            self.assertIn(f"{repo_root.resolve()}:/models/current:ro", sg_cmd)
            self.assertEqual(sg_cmd[sg_cmd.index("--model-path") + 1], f"/models/current/snapshots/{rev}")

            # B. Non-HF escaping symlinks & absolute symlinks fall back to hardlinked flat view under workdir
            ext_dir = root / "external_store"
            ext_dir.mkdir()
            ext_cfg = ext_dir / "config.json"
            ext_wt = ext_dir / "model.safetensors"
            ext_cfg.write_text('{"ext": true}\n', encoding="utf-8")
            ext_wt.write_bytes(b"ext-weights")

            custom_dir = root / "custom_links"
            custom_dir.mkdir()
            os.symlink("../external_store/config.json", custom_dir / "config.json")
            os.symlink(str(ext_wt.resolve()), custom_dir / "model.safetensors")

            flat_out = repro._stage_one_repo(
                label="target",
                repo="Org/Custom",
                rev=rev,
                image="img@sha256:" + "0" * 64,
                source="local",
                workdir=workdir,
                local_dir=custom_dir,
                http_url=None,
            )
            self.assertNotEqual(flat_out, custom_dir.resolve())
            self.assertTrue(str(flat_out).startswith(str((workdir / "weights").resolve())))
            self.assertFalse((flat_out / "config.json").is_symlink())
            self.assertFalse((flat_out / "model.safetensors").is_symlink())
            self.assertEqual((flat_out / "config.json").stat().st_ino, ext_cfg.stat().st_ino)
            self.assertEqual((flat_out / "model.safetensors").stat().st_ino, ext_wt.stat().st_ino)
            flat_cmd = repro.build_engine_container_cmd(
                vllm_spec,
                srv,
                replica_idx=0,
                container_name="qwen38-flat-vllm",
                weights_host_dir=flat_out,
                drafter_host_dir=staged_drafter,
                use_pin=False,
            )
            self.assertIn(f"{flat_out}:/models/current:ro", flat_cmd)
            self.assertEqual(flat_cmd[flat_cmd.index("serve") + 1], "/models/current")

            # HF snapshot containing an absolute symlink cannot rely on parent mount -> falls back to flat view
            abs_repo = root / "hf" / "hub" / "models--Org--AbsLink"
            (abs_repo / "blobs").mkdir(parents=True)
            abs_snap = abs_repo / "snapshots" / rev
            abs_snap.mkdir(parents=True)
            abs_blob = abs_repo / "blobs" / "cfg"
            abs_blob.write_text('{"abs": true}\n', encoding="utf-8")
            os.symlink(str(abs_blob.resolve()), abs_snap / "config.json")
            abs_flat = repro._stage_one_repo(
                label="target",
                repo="Org/AbsLink",
                rev=rev,
                image="img@sha256:" + "0" * 64,
                source="local",
                workdir=workdir,
                local_dir=abs_snap,
                http_url=None,
            )
            self.assertNotEqual(abs_flat, abs_snap.resolve())
            self.assertFalse((abs_flat / "config.json").is_symlink())

            # EXDEV on flat-view fallback raises a clear RuntimeError and leaves no temp dir behind
            with mock.patch.object(os, "link", side_effect=OSError(errno.EXDEV, "Invalid cross-device link")):
                with self.assertRaisesRegex(RuntimeError, "cannot hardlink"):
                    repro._stage_one_repo(
                        label="target",
                        repo="Org/Custom",
                        rev=rev,
                        image="img@sha256:" + "0" * 64,
                        source="local",
                        workdir=workdir,
                        local_dir=custom_dir,
                        http_url=None,
                    )
            leftovers = [p.name for p in (workdir / "weights").iterdir() if p.name.startswith(".")]
            self.assertEqual(leftovers, [])

            # C. Plain directory and internal relative symlink are used as-is
            plain_dir = root / "plain_model"
            (plain_dir / "nested").mkdir(parents=True)
            (plain_dir / "nested" / "real_config.json").write_text('{"plain": true}\n', encoding="utf-8")
            os.symlink("nested/real_config.json", plain_dir / "config.json")
            plain_out = repro._stage_one_repo(
                label="target",
                repo="Org/Plain",
                rev=rev,
                image="img@sha256:" + "0" * 64,
                source="local",
                workdir=workdir,
                local_dir=plain_dir,
                http_url=None,
            )
            self.assertEqual(plain_out, plain_dir.resolve())
            plain_cmd = repro.build_engine_container_cmd(
                vllm_spec,
                srv,
                replica_idx=0,
                container_name="qwen38-plain-vllm",
                weights_host_dir=plain_out,
                drafter_host_dir=staged_drafter,
                use_pin=False,
            )
            self.assertIn(f"{plain_dir.resolve()}:/models/current:ro", plain_cmd)
            self.assertEqual(plain_cmd[plain_cmd.index("serve") + 1], "/models/current")

            # D. Dangling symlinks (both config.json and weight files) and symlink loops fail fast
            dangling_cfg = root / "dangling_cfg"
            dangling_cfg.mkdir()
            os.symlink("../../blobs/nonexistent", dangling_cfg / "config.json")
            with self.assertRaisesRegex(RuntimeError, "dangling symlink"):
                repro._stage_one_repo(
                    label="target",
                    repo="Org/Dangling",
                    rev=rev,
                    image="img@sha256:" + "0" * 64,
                    source="local",
                    workdir=workdir,
                    local_dir=dangling_cfg,
                    http_url=None,
                )

            dangling_wt = root / "dangling_wt"
            dangling_wt.mkdir()
            (dangling_wt / "config.json").write_text("{}\n", encoding="utf-8")
            os.symlink("missing_local_weight.safetensors", dangling_wt / "model.safetensors")
            with self.assertRaisesRegex(RuntimeError, "dangling symlink"):
                repro._stage_one_repo(
                    label="target",
                    repo="Org/DanglingWt",
                    rev=rev,
                    image="img@sha256:" + "0" * 64,
                    source="local",
                    workdir=workdir,
                    local_dir=dangling_wt,
                    http_url=None,
                )

            dangling_hf_repo = root / "hf_cache" / "hub" / "models--Org--DanglingHF"
            dangling_hf_snap = dangling_hf_repo / "snapshots" / rev
            (dangling_hf_repo / "blobs").mkdir(parents=True)
            dangling_hf_snap.mkdir(parents=True)
            (dangling_hf_snap / "config.json").write_text("{}\n", encoding="utf-8")
            os.symlink("../../blobs/missing_blob", dangling_hf_snap / "model.safetensors")
            with self.assertRaisesRegex(RuntimeError, "dangling symlink"):
                repro._stage_one_repo(
                    label="target",
                    repo="Org/DanglingHF",
                    rev=rev,
                    image="img@sha256:" + "0" * 64,
                    source="local",
                    workdir=workdir,
                    local_dir=dangling_hf_snap,
                    http_url=None,
                )

            loop_dir = root / "loop_dir"
            loop_dir.mkdir()
            (loop_dir / "config.json").write_text("{}\n", encoding="utf-8")
            os.symlink("b.json", loop_dir / "a.json")
            os.symlink("a.json", loop_dir / "b.json")
            with self.assertRaisesRegex(RuntimeError, "dangling symlink"):
                repro._stage_one_repo(
                    label="target",
                    repo="Org/Loop",
                    rev=rev,
                    image="img@sha256:" + "0" * 64,
                    source="local",
                    workdir=workdir,
                    local_dir=loop_dir,
                    http_url=None,
                )

            # E. Dry-run with default --source hf emits HF repo-root mount and /models/current/snapshots/<rev>
            p_dry = _run_repro(["--build", "v1-current", "--copies", "1", "--dry-run", "--mock-8xh100"])
            self.assertEqual(p_dry.returncode, 0, p_dry.stderr)
            dry_plan = json.loads(p_dry.stdout)
            dry_cmd0 = dry_plan["docker_commands"][0]
            self.assertTrue(
                any(a.endswith("/models--Qwen--Qwen3.8-27B-FP8:/models/current:ro") for a in dry_cmd0),
                dry_cmd0,
            )
            self.assertEqual(
                dry_cmd0[dry_cmd0.index("serve") + 1],
                f"/models/current/snapshots/{dry_plan['model_revision']}",
            )

    def test_stall_s_defaults_override_and_validation(self) -> None:
        # 1. SpecPilot builds default to --stall-s 60; v1-current omits --stall-s (0 disables).
        for bname in ("v1-specpilot-dflash2", "v1-specpilot-dspark"):
            p = _run_repro(["--build", bname, "--dry-run", "--mock-8xh100"])
            self.assertEqual(p.returncode, 0, p.stderr)
            rcmd = json.loads(p.stdout)["router_command"]
            self.assertIn("--stall-s", rcmd)
            self.assertEqual(rcmd[rcmd.index("--stall-s") + 1], "60")

        p_vllm = _run_repro(["--build", "v1-current", "--dry-run", "--mock-8xh100"])
        self.assertEqual(p_vllm.returncode, 0, p_vllm.stderr)
        self.assertNotIn("--stall-s", json.loads(p_vllm.stdout)["router_command"])

        # 2. CLI --stall-s overrides both SpecPilot (45s and 0 to disable) and v1-current (30.5s).
        p_ov = _run_repro(["--build", "v1-specpilot-dflash2", "--stall-s", "45", "--dry-run", "--mock-8xh100"])
        self.assertEqual(p_ov.returncode, 0, p_ov.stderr)
        rcmd_ov = json.loads(p_ov.stdout)["router_command"]
        self.assertEqual(rcmd_ov[rcmd_ov.index("--stall-s") + 1], "45")

        p_off = _run_repro(["--build", "v1-specpilot-dflash2", "--stall-s", "0", "--dry-run", "--mock-8xh100"])
        self.assertEqual(p_off.returncode, 0, p_off.stderr)
        self.assertNotIn("--stall-s", json.loads(p_off.stdout)["router_command"])

        p_vllm_on = _run_repro(["--build", "v1-current", "--stall-s", "30.5", "--dry-run", "--mock-8xh100"])
        self.assertEqual(p_vllm_on.returncode, 0, p_vllm_on.stderr)
        rcmd_v = json.loads(p_vllm_on.stdout)["router_command"]
        self.assertEqual(rcmd_v[rcmd_v.index("--stall-s") + 1], "30.5")

        # 3. Negative, NaN, and Inf --stall-s values are refused.
        for bad in ("-1", "nan", "inf", "-inf"):
            p_bad = _run_repro(["--build", "v1-specpilot-dflash2", f"--stall-s={bad}", "--dry-run", "--mock-8xh100"])
            self.assertNotEqual(p_bad.returncode, 0, bad)
            self.assertIn("stall_s", p_bad.stderr)

    def test_mock_clean_box_hybrid_stock_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, _, p = _run_repro_with_port_retry(
                lambda base_port, wd: [
                    "--build",
                    "v1-specpilot-dflash2",
                    "--copies",
                    "3",
                    "--stock-fallback-replicas",
                    "1",
                    "--port",
                    str(base_port),
                    "--base-port",
                    str(base_port + 1),
                    "--workdir",
                    str(wd),
                    "--mock-clean-box",
                ],
                port_count=6,
                workdir_root=Path(td),
            )
            self.assertEqual(p.returncode, 0, f"stderr:\n{p.stderr}\nstdout:\n{p.stdout}")
            receipt = json.loads(p.stdout)
            self.assertTrue(receipt["ok"], receipt)
            ver = receipt["verification"]
            self.assertTrue(ver["check_copies"]["ok"], ver["check_copies"])
            self.assertEqual(ver["check_copies"]["copies_live"], 2)
            self.assertEqual(ver["check_copies"]["copies_expected"], 2)
            self.assertTrue(ver["router_stats"]["ok"], ver["router_stats"])
            self.assertEqual(ver["router_stats"]["ready_replicas"], 3)
            self.assertGreater(ver["router_stats"]["picks_by_score"], 0)
            self.assertEqual(ver["router_stats"]["truncated_streams"], 0)
            sf = ver["stock_fallback"]
            self.assertTrue(sf["ok"], sf)
            self.assertEqual(sf["ready"], 1)
            self.assertEqual(sf["expected"], 1)
            self.assertGreaterEqual(sf["routed"], 2)
            self.assertEqual(sf["unavailable"], 0)
            self.assertEqual(sf["probes_ok"], sf["probes_total"])
            self.assertTrue(sf["check_copies"]["ok"], sf["check_copies"])
            self.assertEqual(sf["check_copies"]["copies_live"], 1)
            self.assertEqual(sf["check_copies"]["copies_expected"], 1)

    def test_flat_view_allows_sibling_dir_dag_and_rejects_ancestor_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            workdir = root / "work"
            ext_shared = root / "ext_shared"
            ext_shared.mkdir()
            (ext_shared / "weights.bin").write_bytes(b"dag-payload")

            # Sibling symlinks pointing to the same external directory (DAG, not a cycle) must succeed.
            dag_src = root / "dag_model"
            dag_src.mkdir()
            (dag_src / "config.json").write_text("{}\n", encoding="utf-8")
            os.symlink(str(ext_shared), dag_src / "branch_a")
            os.symlink(str(ext_shared), dag_src / "branch_b")

            flat = repro._flat_view("target", dag_src.resolve(), workdir)
            self.assertEqual((flat / "branch_a" / "weights.bin").read_bytes(), b"dag-payload")
            self.assertEqual((flat / "branch_b" / "weights.bin").read_bytes(), b"dag-payload")
            self.assertEqual(
                os.stat(flat / "branch_a" / "weights.bin").st_ino,
                os.stat(ext_shared / "weights.bin").st_ino,
            )
            self.assertEqual(
                os.stat(flat / "branch_b" / "weights.bin").st_ino,
                os.stat(ext_shared / "weights.bin").st_ino,
            )

            # True ancestor directory cycle must still raise symlink directory cycle.
            cyc_src = root / "cyc_model"
            cyc_sub = cyc_src / "sub"
            cyc_sub.mkdir(parents=True)
            os.symlink(str(cyc_src), cyc_sub / "loop_back")
            with self.assertRaisesRegex(RuntimeError, "symlink directory cycle"):
                repro._flat_view("target", cyc_src.resolve(), workdir)

    def test_router_host_and_least_homes_policy(self) -> None:
        # 1. Default dry-run emits --host 127.0.0.1; non-loopback --router-host 0.0.0.0 fails closed without
        #    CLIENT_API_KEY unless --allow-unauthenticated-remote is passed, then emits --host 0.0.0.0 with loopback probe URL.
        with tempfile.TemporaryDirectory() as env_td:
            clean = _clean_env(Path(env_td))
            p_def = _run_repro(["--build", "v1-current", "--dry-run", "--mock-8xh100"], env=clean)
            self.assertEqual(p_def.returncode, 0, p_def.stderr)
            def_plan = json.loads(p_def.stdout)
            def_rcmd = def_plan["router_command"]
            self.assertIn("--host", def_rcmd)
            self.assertEqual(def_rcmd[def_rcmd.index("--host") + 1], "127.0.0.1")
            self.assertEqual(def_plan["router_url"], "http://127.0.0.1:8000")

            p_fail = _run_repro(
                ["--build", "v1-current", "--router-host", "0.0.0.0", "--dry-run", "--mock-8xh100"],
                env=clean,
            )
            self.assertNotEqual(p_fail.returncode, 0)
            self.assertIn("CLIENT_API_KEY", p_fail.stderr)
            self.assertIn("--allow-unauthenticated-remote", p_fail.stderr)

            p = _run_repro(
                [
                    "--build",
                    "v1-current",
                    "--router-host",
                    "0.0.0.0",
                    "--allow-unauthenticated-remote",
                    "--dry-run",
                    "--mock-8xh100",
                ],
                env=clean,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            plan = json.loads(p.stdout)
            rcmd = plan["router_command"]
            self.assertIn("--host", rcmd)
            self.assertEqual(rcmd[rcmd.index("--host") + 1], "0.0.0.0")
            self.assertEqual(plan["router_url"], "http://127.0.0.1:8000")

        # 2. Invalid --router-host and invalid --router-policy are rejected.
        p_bad_host = _run_repro(["--build", "v1-current", "--router-host", "bad host", "--dry-run", "--mock-8xh100"])
        self.assertNotEqual(p_bad_host.returncode, 0)
        self.assertIn("invalid router host", p_bad_host.stderr)

        p_bad_pol = _run_repro(["--build", "v1-current", "--router-policy", "bogus", "--dry-run", "--mock-8xh100"])
        self.assertNotEqual(p_bad_pol.returncode, 0)

        # 3. End-to-end mock clean-box rehearsal under --router-policy least-homes.
        with tempfile.TemporaryDirectory() as td:
            _, _, p_mock = _run_repro_with_port_retry(
                lambda base_port, wd: [
                    "--build",
                    "v1-current",
                    "--copies",
                    "2",
                    "--router-policy",
                    "least-homes",
                    "--port",
                    str(base_port),
                    "--base-port",
                    str(base_port + 1),
                    "--workdir",
                    str(wd),
                    "--mock-clean-box",
                ],
                port_count=4,
                workdir_root=Path(td),
            )
            self.assertEqual(p_mock.returncode, 0, f"stderr:\n{p_mock.stderr}\nstdout:\n{p_mock.stdout}")
            receipt = json.loads(p_mock.stdout)
            self.assertTrue(receipt["ok"], receipt)
            rstats = receipt["verification"]["router_stats"]
            self.assertTrue(rstats["ok"], rstats)
            self.assertEqual(rstats["policy"], "least-homes")
            self.assertGreater(rstats["picks_by_score"], 0)
            self.assertGreater(rstats["homes_total"], 0)
            self.assertEqual(rstats["stalls_total"], 0)

        # 4. Fail-closed verification checks: least-homes requires picks_by_score > 0 and stalls_total == 0.
        _, lh_spec = repro.load_and_validate_build(
            REPRO_DIR / "best_build.json",
            "v1-current",
            copies_override=1,
            router_policy_override="least-homes",
        )
        for case_name, stats_payload, expect_ok, expect_stalls in (
            (
                "least_homes_healthy",
                {
                    "truncated_streams": 0,
                    "replicas": [
                        {"ready": True, "picks_by_score": 8, "picks_by_rotation": 8, "stalls": 0, "homes": 2}
                    ],
                },
                True,
                0,
            ),
            (
                "least_homes_zero_score",
                {
                    "truncated_streams": 0,
                    "replicas": [
                        {"ready": True, "picks_by_score": 0, "picks_by_rotation": 16, "stalls": 0, "homes": 2}
                    ],
                },
                False,
                0,
            ),
            (
                "nonzero_stalls",
                {
                    "truncated_streams": 0,
                    "replicas": [
                        {"ready": True, "picks_by_score": 8, "picks_by_rotation": 8, "stalls": 1, "homes": 2}
                    ],
                },
                False,
                1,
            ),
            (
                "stock_fallback_nonzero_stalls",
                {
                    "truncated_streams": 0,
                    "replicas": [
                        {"ready": True, "picks_by_score": 8, "picks_by_rotation": 8, "stalls": 0, "homes": 2}
                    ],
                    "stock_fallback": {
                        "replicas": [
                            {"ready": True, "stalls": 1}
                        ]
                    },
                },
                False,
                1,
            ),
        ):
            with tempfile.TemporaryDirectory() as td:
                wd = Path(td)
                (wd / "logs").mkdir()
                mname = str(lh_spec["served_model_name"])

                def _fake_get(url: str, timeout_s: float = 10.0) -> tuple[int, str]:
                    if url.endswith("/metrics"):
                        return 200, "vllm:num_requests_finished 10\n"
                    if url.endswith("/v1/models"):
                        return 200, json.dumps({"data": [{"id": mname}]})
                    if url.endswith("/router/stats"):
                        return 200, json.dumps(stats_payload)
                    raise AssertionError(f"unexpected GET {url}")

                def _fake_post(_url: str, _payload: dict[str, Any], timeout_s: float = 120.0) -> tuple[int, dict[str, Any]]:
                    return 200, {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

                def _fake_sse(_url: str, _payload: dict[str, Any], timeout_s: float = 120.0) -> dict[str, Any]:
                    return {"ok": True, "chunks": 2, "finish_reason": "stop", "saw_done": True, "error": None}

                with (
                    mock.patch.object(repro, "http_get_text", side_effect=_fake_get),
                    mock.patch.object(repro, "http_post_json", side_effect=_fake_post),
                    mock.patch.object(repro, "http_post_sse", side_effect=_fake_sse),
                    mock.patch.object(
                        repro.check_copies,
                        "check",
                        return_value={"ok": True, "copies_live": 1, "copies_expected": 1},
                    ),
                ):
                    ver = repro.run_verification(
                        lh_spec,
                        router_url="http://127.0.0.1:18000",
                        replica_urls=["http://127.0.0.1:18100"],
                        workdir=wd,
                    )
                self.assertEqual(ver["router_stats"]["ok"], expect_ok, f"{case_name}: {ver['router_stats']}")
                self.assertEqual(ver["ok"], expect_ok, case_name)
                self.assertEqual(ver["router_stats"]["stalls_total"], expect_stalls)

        # 5. Direct unit test of vendored router.py _pick_least_homes skew guards (hit balance + miss open<=min+1).
        import importlib.util

        router_path = REPRO_DIR / "runtime" / "router.py"
        spec = importlib.util.spec_from_file_location("vendored_router_lh_test", router_path)
        assert spec is not None and spec.loader is not None
        router_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(router_mod)

        shared_prompt = "shared-prefix-block-" * 4
        rt = router_mod.Router(
            ["http://127.0.0.1:9200", "http://127.0.0.1:9201"],
            policy="least-homes",
            balance=2,
            block=16,
            min_match=2,
        )
        for rep in rt.reps:
            rep.ready = True
        r_seed, _, _, _ = rt.pick_with_work({"prompt": shared_prompt})
        assert r_seed is not None
        home = r_seed
        other = next(x for x in rt.reps if x is not home)
        home.open = 2
        other.open = 0
        r_hit, _, _, _ = rt.pick_with_work({"prompt": shared_prompt + " turn2"})
        assert r_hit is not None
        self.assertEqual(r_hit.url, home.url)
        home.open = 3
        other.open = 0
        r_ovf, _, _, _ = rt.pick_with_work({"prompt": shared_prompt + " turn3"})
        assert r_ovf is not None
        self.assertEqual(r_ovf.url, other.url)

        # balance=0 keeps prefix hits sticky regardless of open skew.
        rt_unb = router_mod.Router(
            ["http://127.0.0.1:9210", "http://127.0.0.1:9211"],
            policy="least-homes",
            balance=0,
            block=16,
            min_match=2,
        )
        for rep in rt_unb.reps:
            rep.ready = True
        r_seed2, _, _, _ = rt_unb.pick_with_work({"prompt": shared_prompt})
        assert r_seed2 is not None
        other2 = next(x for x in rt_unb.reps if x is not r_seed2)
        r_seed2.open = 10
        other2.open = 0
        r_sticky, _, _, _ = rt_unb.pick_with_work({"prompt": shared_prompt + " turn2"})
        assert r_sticky is not None
        self.assertEqual(r_sticky.url, r_seed2.url)

        # Miss skew guard: new conversation skips fewest-homes replica if open > min(open) + 1.
        rt_miss = router_mod.Router(
            ["http://127.0.0.1:9220", "http://127.0.0.1:9221"],
            policy="least-homes",
            balance=2,
            block=16,
            min_match=2,
        )
        for rep in rt_miss.reps:
            rep.ready = True
        r0, r1 = rt_miss.reps
        for h in ("h1", "h2", "h3"):
            r1.remember_home(h)
        r0.open = 2
        r1.open = 0
        r_pick1, _, _, _ = rt_miss.pick_with_work({"prompt": "fresh-convo-alpha-" * 3})
        assert r_pick1 is not None
        self.assertEqual(r_pick1.url, r1.url)
        r0.open = 1
        r1.open = 0
        r_pick2, _, _, _ = rt_miss.pick_with_work({"prompt": "fresh-convo-beta-" * 3})
        assert r_pick2 is not None
        self.assertEqual(r_pick2.url, r0.url)

    def test_vllm_tp2_dflash2_promoted_offline_drafter_and_staging(self) -> None:
        # 1. Retired candidate key is refused even with --allow-candidate; promoted v1-vllm-tp2-dflash2 runs without it.
        p_old = _run_repro(
            ["--build", "v1-vllm-tp2-dflash2-candidate", "--allow-candidate", "--dry-run", "--mock-8xh100"]
        )
        self.assertNotEqual(p_old.returncode, 0)
        self.assertIn("unknown build", p_old.stderr.lower())

        # 2. Dry-run without --allow-candidate produces 4x2 TP=2, CSV-quoted --gpus, offline drafter mount & JSON.
        for build_name in ("v1-current", "v1-vllm-tp2-dflash2"):
            args = ["--build", build_name, "--dry-run", "--mock-8xh100"]
            p = _run_repro(args)
            self.assertEqual(p.returncode, 0, p.stderr)
            plan = json.loads(p.stdout)
            self.assertEqual(plan["status"], "v1-default")
            self.assertEqual(plan["layout"], "4x2")
            self.assertEqual(len(plan["docker_commands"]), 4)
            self.assertEqual(plan["tp"], 2)
            self.assertEqual(plan["image"], PINNED_VLLM_034_IMAGE)
            self.assertEqual(plan["model_repo"], PINNED_TARGET_REPO)
            self.assertEqual(plan["model_revision"], PINNED_TARGET_REVISION)
            self.assertEqual(plan["drafter_repo"], PINNED_REDHAT_DFLASH2_REPO)
            self.assertEqual(plan["drafter_revision"], PINNED_REDHAT_DFLASH2_REVISION)
            cmd0 = plan["docker_commands"][0]
            self.assertEqual(cmd0[cmd0.index("--gpus") + 1], '"device=0,1"')
            self.assertIn(PINNED_VLLM_034_IMAGE, cmd0)
            self.assertIn(f"/models/current/snapshots/{PINNED_TARGET_REVISION}", cmd0)
            self.assertTrue(any(":/models/drafter:ro" in a for a in cmd0), cmd0)
            self.assertIn("--enable-prefix-caching", cmd0)
            self.assertIsNone(plan["gpu_memory_utilization"])
            self.assertFalse(
                any(a == "--gpu-memory-utilization" or a.startswith("--gpu-memory-utilization=") for a in cmd0),
                cmd0,
            )
            self.assertEqual(cmd0[cmd0.index("--allowed-media-domains") + 1], "none.invalid")
            self.assertIn("VLLM_USAGE_STATS_DISABLED=1", cmd0)
            self.assertIn("HF_DATASETS_OFFLINE=1", cmd0)
            self.assertFalse(
                any(a == "--kv-cache-dtype" or a.startswith("--kv-cache-dtype=") for a in cmd0),
                cmd0,
            )
            self.assertIn("--speculative-config", cmd0)
            sc = json.loads(cmd0[cmd0.index("--speculative-config") + 1])
            self.assertEqual(sc["method"], "dflash")
            self.assertEqual(sc["num_speculative_tokens"], 4)
            self.assertEqual(sc["model"], f"/models/drafter/snapshots/{PINNED_REDHAT_DFLASH2_REVISION}")
            self.assertNotIn("revision", sc)
            self.assertEqual(cmd0[cmd0.index("--mamba-ssm-cache-dtype") + 1], "float32")
            self.assertIn("--enable-prompt-tokens-details", cmd0)

        # 3. stage_weights(source="local") stages BOTH target and drafter for promoted speculative vLLM build.
        _, vspec = repro.load_and_validate_build(REPRO_DIR / "best_build.json", "v1-vllm-tp2-dflash2")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tdir = root / "target"
            ddir = root / "drafter"
            tdir.mkdir()
            ddir.mkdir()
            (tdir / "config.json").write_text("{}\n", encoding="utf-8")
            (ddir / "config.json").write_text("{}\n", encoding="utf-8")
            staged_t, staged_d = repro.stage_weights(
                vspec,
                source="local",
                workdir=root / "work",
                weights_dir=tdir,
                drafter_dir=ddir,
                weights_url=None,
                drafter_url=None,
            )
            self.assertEqual(staged_t, tdir.resolve())
            self.assertEqual(staged_d, ddir.resolve())

        # 4. Direct validation rejects invalid vllm_speculative_config.num_speculative_tokens and drafter_revision.
        bad_rev_spec = json.loads(json.dumps(vspec))
        bad_rev_spec["drafter_revision"] = "not-a-40-hex-sha"
        with self.assertRaisesRegex(ValueError, "drafter_revision"):
            repro._validate_single_spec("v1-vllm-tp2-dflash2", bad_rev_spec)

        for bad_nst in (0, -1, True, None):
            bad_nst_spec = json.loads(json.dumps(vspec))
            bad_nst_spec["vllm_speculative_config"]["num_speculative_tokens"] = bad_nst
            with self.assertRaisesRegex(ValueError, "num_speculative_tokens"):
                repro._validate_single_spec("v1-vllm-tp2-dflash2", bad_nst_spec)
        bad_str_spec = json.loads(json.dumps(vspec))
        bad_str_spec["vllm_speculative_config"]["num_speculative_tokens"] = "not-an-int"
        with self.assertRaises(ValueError):
            repro._validate_single_spec("v1-vllm-tp2-dflash2", bad_str_spec)

    def test_specpilot_bf16kv_candidate_fp8kv_removed_and_engine_override_flags(self) -> None:
        # 1. Disqualified FP8 KV candidate is removed (rejected even with --allow-candidate).
        p_fp8_removed = _run_repro(
            ["--build", "v1-specpilot-fp8kv-candidate", "--allow-candidate", "--dry-run", "--mock-8xh100"]
        )
        self.assertNotEqual(p_fp8_removed.returncode, 0)
        self.assertIn("unknown build", p_fp8_removed.stderr.lower())

        # 2. v1-specpilot-bf16kv-candidate (S0 think-ON parity candidate): refused without --allow-candidate; emits BF16 KV flags.
        p_bf16_ref = _run_repro(["--build", "v1-specpilot-bf16kv-candidate", "--dry-run", "--mock-8xh100"])
        self.assertNotEqual(p_bf16_ref.returncode, 0)
        self.assertIn("allow-candidate", p_bf16_ref.stderr)

        p_bf16 = _run_repro(
            ["--build", "v1-specpilot-bf16kv-candidate", "--allow-candidate", "--dry-run", "--mock-8xh100"]
        )
        self.assertEqual(p_bf16.returncode, 0, p_bf16.stderr)
        bf16_cmd0 = json.loads(p_bf16.stdout)["docker_commands"][0]
        self.assertEqual(bf16_cmd0.count("--kv-cache-dtype"), 1)
        self.assertEqual(bf16_cmd0[bf16_cmd0.index("--kv-cache-dtype") + 1], "auto")
        self.assertEqual(bf16_cmd0[bf16_cmd0.index("--max-total-tokens") + 1], "262144")
        self.assertEqual(bf16_cmd0[bf16_cmd0.index("--max-mamba-cache-size") + 1], "64")
        self.assertEqual(bf16_cmd0[bf16_cmd0.index("--max-running-requests") + 1], "16")
        self.assertEqual(bf16_cmd0[bf16_cmd0.index("--cuda-graph-max-bs-decode") + 1], "16")
        self.assertEqual(bf16_cmd0.count("--chunked-prefill-size"), 1)
        self.assertEqual(bf16_cmd0[bf16_cmd0.index("--chunked-prefill-size") + 1], "2048")
        self.assertEqual(bf16_cmd0.count("--mamba-radix-cache-strategy"), 1)
        self.assertEqual(bf16_cmd0[bf16_cmd0.index("--mamba-radix-cache-strategy") + 1], "extra_buffer_lazy")
        self.assertIn("SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1", bf16_cmd0)
        self.assertIn("SPECPILOT_X4_POST_KV_RESERVE_GIB=7.0", bf16_cmd0)
        self.assertIn("SPECPILOT_K001_SAMPLE=1", bf16_cmd0)
        self.assertTrue(any(a.startswith("NVCC_PREPEND_FLAGS=") for a in bf16_cmd0), bf16_cmd0)
        self.assertFalse(any("SGLANG_HEALTH_CHECK_TIMEOUT=" in a for a in bf16_cmd0), bf16_cmd0)

        # 3. Overrides on v1-specpilot-dflash2 deduplicate --kv-cache-dtype and emit new flags cleanly.
        p_ov = _run_repro(
            [
                "--build",
                "v1-specpilot-dflash2",
                "--kv-cache-dtype",
                "fp8_e4m3",
                "--chunked-prefill-size",
                "2048",
                "--mamba-radix-cache-strategy",
                "extra_buffer_lazy",
                "--dry-run",
                "--mock-8xh100",
            ]
        )
        self.assertEqual(p_ov.returncode, 0, p_ov.stderr)
        ov_cmd0 = json.loads(p_ov.stdout)["docker_commands"][0]
        self.assertEqual(ov_cmd0.count("--kv-cache-dtype"), 1)
        self.assertEqual(ov_cmd0[ov_cmd0.index("--kv-cache-dtype") + 1], "fp8_e4m3")
        self.assertEqual(ov_cmd0.count("--chunked-prefill-size"), 1)
        self.assertEqual(ov_cmd0[ov_cmd0.index("--chunked-prefill-size") + 1], "2048")
        self.assertEqual(ov_cmd0.count("--mamba-radix-cache-strategy"), 1)
        self.assertEqual(ov_cmd0[ov_cmd0.index("--mamba-radix-cache-strategy") + 1], "extra_buffer_lazy")

        # 4. vLLM rejects S-arm-only flags; invalid chunked-prefill-size (< 128) is rejected.
        for bad_args in (
            ["--build", "v1-current", "--kv-cache-dtype", "fp8_e4m3"],
            ["--build", "v1-current", "--chunked-prefill-size", "2048"],
            ["--build", "v1-current", "--mamba-radix-cache-strategy", "extra_buffer_lazy"],
            ["--build", "v1-specpilot-dflash2", "--chunked-prefill-size", "64"],
        ):
            p_bad = _run_repro(bad_args + ["--dry-run", "--mock-8xh100"])
            self.assertNotEqual(p_bad.returncode, 0, bad_args)

        # 5. _strip_cli_flag removes both flag and value token; build_engine_container_cmd strips stale extra_engine_args.
        self.assertEqual(
            repro._strip_cli_flag(
                ["--a", "1", "--kv-cache-dtype", "auto", "--b=2", "--kv-cache-dtype=fp8", "--c"],
                "--kv-cache-dtype",
            ),
            ["--a", "1", "--b=2", "--c"],
        )
        _, bf16_spec = repro.load_and_validate_build(
            REPRO_DIR / "best_build.json", "v1-specpilot-bf16kv-candidate", allow_candidate=True
        )
        bf16_spec["extra_engine_args"] = list(bf16_spec["extra_engine_args"]) + [
            "--chunked-prefill-size",
            "9999",
            "--mamba-radix-cache-strategy",
            "stale_strat",
            "--kv-cache-dtype",
            "stale_kv",
        ]
        srv0 = {"port": 8100, "cuda_visible_devices": "0", "docker_pin_args": [], "docker_env": {}}
        stripped_cmd = repro.build_engine_container_cmd(
            bf16_spec,
            srv0,
            replica_idx=0,
            container_name="qwen38-repro-strip-test",
            weights_host_dir=Path("/tmp/weights"),
            drafter_host_dir=Path("/tmp/drafter"),
            use_pin=False,
        )
        self.assertEqual(stripped_cmd.count("--chunked-prefill-size"), 1)
        self.assertEqual(stripped_cmd[stripped_cmd.index("--chunked-prefill-size") + 1], "2048")
        self.assertNotIn("9999", stripped_cmd)
        self.assertEqual(stripped_cmd.count("--mamba-radix-cache-strategy"), 1)
        self.assertEqual(stripped_cmd[stripped_cmd.index("--mamba-radix-cache-strategy") + 1], "extra_buffer_lazy")
        self.assertNotIn("stale_strat", stripped_cmd)
        self.assertEqual(stripped_cmd.count("--kv-cache-dtype"), 1)
        self.assertEqual(stripped_cmd[stripped_cmd.index("--kv-cache-dtype") + 1], "auto")
        self.assertNotIn("stale_kv", stripped_cmd)

        p_bf16_ov = _run_repro(
            [
                "--build",
                "v1-specpilot-bf16kv-candidate",
                "--allow-candidate",
                "--chunked-prefill-size",
                "4096",
                "--mamba-radix-cache-strategy",
                "extra_buffer",
                "--dry-run",
                "--mock-8xh100",
            ]
        )
        self.assertEqual(p_bf16_ov.returncode, 0, p_bf16_ov.stderr)
        bf16_ov_cmd0 = json.loads(p_bf16_ov.stdout)["docker_commands"][0]
        self.assertEqual(bf16_ov_cmd0.count("--chunked-prefill-size"), 1)
        self.assertEqual(bf16_ov_cmd0[bf16_ov_cmd0.index("--chunked-prefill-size") + 1], "4096")
        self.assertNotIn("2048", bf16_ov_cmd0)
        self.assertEqual(bf16_ov_cmd0.count("--mamba-radix-cache-strategy"), 1)
        self.assertEqual(bf16_ov_cmd0[bf16_ov_cmd0.index("--mamba-radix-cache-strategy") + 1], "extra_buffer")
        self.assertNotIn("extra_buffer_lazy", bf16_ov_cmd0)

    def test_vendored_router_sse_done_framing(self) -> None:
        import importlib.util
        import urllib.request

        router_path = REPRO_DIR / "runtime" / "router.py"
        spec = importlib.util.spec_from_file_location("vendored_router_sse_done_test", router_path)
        assert spec is not None and spec.loader is not None
        router_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(router_mod)

        # 1. Direct DONE_LINE regex checks: horizontal whitespace + line-anchored + newline required.
        dl = router_mod.DONE_LINE
        self.assertIsNotNone(dl.search(b"data: [DONE]\n"))
        self.assertIsNotNone(dl.search(b"data:  [DONE]\t\r\n"))
        self.assertIsNotNone(dl.search(b"data:[DONE]\n"))
        self.assertIsNotNone(dl.search(b"data: {\"a\":1}\n\ndata: [DONE]\n"))
        self.assertIsNone(dl.search(b"data: [DONE]"))  # read boundary is not a line ending
        self.assertIsNone(dl.search(b"data: [DONE] trailing\n"))
        self.assertIsNone(
            dl.search(b'data: {"choices":[{"delta":{"content":"literal data: [DONE] inside"}}]}\n\n')
        )
        self.assertIsNone(dl.search(b"data: \n[DONE]\n"))

        # 2. Live SSE proxy through vendored router.py covering embedded literal, split marker, and EOF marker.
        cases: dict[str, list[bytes]] = {
            "embedded": [
                b'data: {"choices":[{"delta":{"content":"before data: [DONE]',
                b' after"}}]}\n\n',
                b'data: {"choices":[{"delta":{"content":"tail"},"finish_reason":"stop"}]}\n\n',
                b"data: [DONE]\n\n",
                b"data: should-be-dropped\n\n",
            ],
            "split_crlf": [
                b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n',
                b"data:  [DO",
                b"NE]\t\r\n\n",
            ],
            "eof_no_nl": [
                b'data: {"choices":[{"delta":{"content":"eof"},"finish_reason":"stop"}]}\n\n',
                b"data: [DONE]",
            ],
        }

        class _MockSSEUpstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    self.send_response(200)
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    self.wfile.write(b"ok")
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n)
                req = json.loads(raw.decode("utf-8"))
                chunks = cases[req["case"]]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for c in chunks:
                    self.wfile.write(f"{len(c):x}\r\n".encode("ascii") + c + b"\r\n")
                    self.wfile.flush()
                    time.sleep(0.01)
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        upstream = _ThreadedHTTPServer(("127.0.0.1", 0), _MockSSEUpstream)
        up_port = upstream.server_address[1]
        up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        up_thread.start()

        rt = router_mod.Router([f"http://127.0.0.1:{up_port}"], policy="round-robin")
        rt.reps[0].ready = True
        proxy = _ThreadedHTTPServer(("127.0.0.1", 0), router_mod.make_handler(rt))
        proxy_port = proxy.server_address[1]
        proxy_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        proxy_thread.start()

        try:
            def _post_sse(case_name: str) -> bytes:
                body = json.dumps({"case": case_name, "stream": True}).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    self.assertEqual(resp.status, 200)
                    return resp.read()

            # Case 1: embedded literal data: [DONE] must pass through intact; trailing data after real [DONE] dropped.
            b_emb = _post_sse("embedded")
            self.assertIn(b'before data: [DONE] after', b_emb)
            self.assertIn(b'"content":"tail"', b_emb)
            self.assertNotIn(b"should-be-dropped", b_emb)
            self.assertTrue(b_emb.endswith(b"data: [DONE]\n\n"), b_emb)

            # Case 2: split CRLF [DONE] line is recognized and emitted once cleanly at stream end.
            b_split = _post_sse("split_crlf")
            self.assertIn(b'"content":"ok"', b_split)
            self.assertTrue(b_split.endswith(b"data: [DONE]\n\n"), b_split)
            self.assertEqual(b_split.count(b"data: [DONE]"), 1, b_split)

            # Case 3: EOF data: [DONE] without trailing newline is recognized and not duplicated.
            b_eof = _post_sse("eof_no_nl")
            self.assertIn(b'"content":"eof"', b_eof)
            self.assertTrue(b_eof.endswith(b"data: [DONE]\n\n"), b_eof)
            self.assertEqual(b_eof.count(b"data: [DONE]"), 1, b_eof)
        finally:
            proxy.shutdown()
            proxy.server_close()
            upstream.shutdown()
            upstream.server_close()

    def test_router_max_open_per_replica_wiring_validation_and_429(self) -> None:
        import importlib.util
        import urllib.error
        import urllib.request

        # 1. All manifest builds (including frozen V1 4x2 v1-current / v1-vllm-tp2-dflash2, matching measured V88)
        # declare router.max_open_per_replica == 0 (uncapped) and omit --max-open-per-replica by default.
        manifest = json.loads((REPRO_DIR / "best_build.json").read_text(encoding="utf-8"))
        for bname, entry in manifest["builds"].items():
            self.assertEqual(entry["router"].get("max_open_per_replica"), 0, bname)
            extra = ["--allow-candidate"] if entry.get("status") == "candidate" else []
            if entry.get("target_overlay"):
                extra += ["--target-overlay-dir", str(REPRO_DIR)]
            p = _run_repro(["--build", bname, *extra, "--dry-run", "--mock-8xh100"])
            self.assertEqual(p.returncode, 0, f"{bname}: {p.stderr}")
            rcmd = json.loads(p.stdout)["router_command"]
            self.assertNotIn("--max-open-per-replica", rcmd, bname)

        # 2. CLI --router-max-open-per-replica overrides manifest 0 (including boundary 1 and 20).
        for bname in ("v1-current", "v1-vllm-tp2-dflash2", "v1-specpilot-dflash2"):
            for cap in (1, 20):
                p_ov = _run_repro(
                    [
                        "--build",
                        bname,
                        "--router-max-open-per-replica",
                        str(cap),
                        "--dry-run",
                        "--mock-8xh100",
                    ]
                )
                self.assertEqual(p_ov.returncode, 0, f"{bname} cap={cap}: {p_ov.stderr}")
                rcmd = json.loads(p_ov.stdout)["router_command"]
                self.assertIn("--max-open-per-replica", rcmd)
                self.assertEqual(rcmd[rcmd.index("--max-open-per-replica") + 1], str(cap))

        # 3. Manifest non-zero value emits flag; CLI 0 disables it; manifest absent/None omits flag.
        with tempfile.TemporaryDirectory() as td:
            m_set = Path(td) / "manifest_cap20.json"
            m_data = json.loads(json.dumps(manifest))
            m_data["builds"]["v1-current"]["router"]["max_open_per_replica"] = 20
            m_set.write_text(json.dumps(m_data), encoding="utf-8")

            p_m20 = _run_repro(["--manifest", str(m_set), "--build", "v1-current", "--dry-run", "--mock-8xh100"])
            self.assertEqual(p_m20.returncode, 0, p_m20.stderr)
            rcmd_m20 = json.loads(p_m20.stdout)["router_command"]
            self.assertEqual(rcmd_m20[rcmd_m20.index("--max-open-per-replica") + 1], "20")

            p_m0 = _run_repro(
                [
                    "--manifest",
                    str(m_set),
                    "--build",
                    "v1-current",
                    "--router-max-open-per-replica",
                    "0",
                    "--dry-run",
                    "--mock-8xh100",
                ]
            )
            self.assertEqual(p_m0.returncode, 0, p_m0.stderr)
            self.assertNotIn("--max-open-per-replica", json.loads(p_m0.stdout)["router_command"])

            for label, mut_val in (("absent", "__DELETE__"), ("none", None)):
                m_opt = Path(td) / f"manifest_{label}.json"
                m_opt_data = json.loads(json.dumps(manifest))
                if mut_val == "__DELETE__":
                    m_opt_data["builds"]["v1-current"]["router"].pop("max_open_per_replica", None)
                else:
                    m_opt_data["builds"]["v1-current"]["router"]["max_open_per_replica"] = None
                m_opt.write_text(json.dumps(m_opt_data), encoding="utf-8")
                _, opt_spec = repro.load_and_validate_build(m_opt, "v1-current")
                opt_cmd = repro.build_router_cmd(opt_spec, ["http://127.0.0.1:8100"])
                self.assertNotIn("--max-open-per-replica", opt_cmd, label)

            # Invalid manifest values rejected by load_and_validate_build.
            for bad in (-1, True, False, 20.5, "20"):
                m_bad = Path(td) / f"manifest_bad_{type(bad).__name__}_{bad}.json"
                m_bad_data = json.loads(json.dumps(manifest))
                m_bad_data["builds"]["v1-current"]["router"]["max_open_per_replica"] = bad
                m_bad.write_text(json.dumps(m_bad_data), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "max_open_per_replica"):
                    repro.load_and_validate_build(m_bad, "v1-current")

        # 4. Fail-closed validation on CLI, load_and_validate_build override, and direct build_router_cmd.
        for bad_cli in ("-1", "abc"):
            p_bad = _run_repro(
                [
                    "--build",
                    "v1-current",
                    f"--router-max-open-per-replica={bad_cli}",
                    "--dry-run",
                    "--mock-8xh100",
                ]
            )
            self.assertNotEqual(p_bad.returncode, 0, bad_cli)
            if bad_cli == "-1":
                self.assertIn("max_open_per_replica", p_bad.stderr)

        _, base_spec = repro.load_and_validate_build(REPRO_DIR / "best_build.json", "v1-current")
        for bad in (-1, True, False, 20.5, "20"):
            with self.assertRaisesRegex(ValueError, "max_open_per_replica"):
                repro.load_and_validate_build(
                    REPRO_DIR / "best_build.json",
                    "v1-current",
                    router_max_open_per_replica_override=bad,  # type: ignore[arg-type]
                )
            bad_spec = json.loads(json.dumps(base_spec))
            bad_spec["router"]["max_open_per_replica"] = bad
            with self.assertRaisesRegex(ValueError, "max_open_per_replica"):
                repro.build_router_cmd(bad_spec, ["http://127.0.0.1:8100"])

        # Direct build_router_cmd boundary checks: 0 omitted, 1 emitted, 20 emitted.
        for mo_val, expect_present in ((0, False), (1, True), (20, True)):
            d_spec = json.loads(json.dumps(base_spec))
            d_spec["router"]["max_open_per_replica"] = mo_val
            d_cmd = repro.build_router_cmd(d_spec, ["http://127.0.0.1:8100"])
            if expect_present:
                self.assertEqual(d_cmd[d_cmd.index("--max-open-per-replica") + 1], str(mo_val))
            else:
                self.assertNotIn("--max-open-per-replica", d_cmd)

        # 5. End-to-end --mock-clean-box with --router-max-open-per-replica 20 reports cap in live /router/stats.
        with tempfile.TemporaryDirectory() as td:
            _, _, p_mock = _run_repro_with_port_retry(
                lambda base_port, wd: [
                    "--build",
                    "v1-current",
                    "--copies",
                    "2",
                    "--router-max-open-per-replica",
                    "20",
                    "--port",
                    str(base_port),
                    "--base-port",
                    str(base_port + 1),
                    "--workdir",
                    str(wd),
                    "--mock-clean-box",
                ],
                port_count=4,
                workdir_root=Path(td),
            )
            self.assertEqual(p_mock.returncode, 0, f"stderr:\n{p_mock.stderr}\nstdout:\n{p_mock.stdout}")
            receipt = json.loads(p_mock.stdout)
            self.assertTrue(receipt["ok"], receipt)
            rstats = receipt["verification"]["router_stats"]
            self.assertEqual(rstats["max_open_per_replica"], 20)
            self.assertEqual(rstats["rejected_429"], 0)
            self.assertEqual(rstats["rejected_429_per_replica"], 0)

        # 6. run_verification surfaces max_open_per_replica, rejected_429, and rejected_429_per_replica.
        _, v_spec = repro.load_and_validate_build(REPRO_DIR / "best_build.json", "v1-current", copies_override=1)
        for stats_payload, exp_mo, exp_429, exp_429_rep in (
            (
                {
                    "truncated_streams": 0,
                    "max_open_per_replica": 20,
                    "rejected_429": 7,
                    "rejected_429_per_replica": 5,
                    "replicas": [
                        {"ready": True, "picks_by_score": 4, "picks_by_rotation": 4, "stalls": 0, "homes": 1}
                    ],
                },
                20,
                7,
                5,
            ),
            (
                {
                    "truncated_streams": 0,
                    "replicas": [
                        {"ready": True, "picks_by_score": 4, "picks_by_rotation": 4, "stalls": 0, "homes": 1}
                    ],
                },
                0,
                0,
                0,
            ),
        ):
            with tempfile.TemporaryDirectory() as td:
                wd = Path(td)
                (wd / "logs").mkdir()
                mname = str(v_spec["served_model_name"])

                def _fake_get(url: str, timeout_s: float = 10.0, payload: dict[str, Any] = stats_payload) -> tuple[int, str]:
                    if url.endswith("/metrics"):
                        return 200, "vllm:num_requests_finished 10\n"
                    if url.endswith("/v1/models"):
                        return 200, json.dumps({"data": [{"id": mname}]})
                    if url.endswith("/router/stats"):
                        return 200, json.dumps(payload)
                    raise AssertionError(f"unexpected GET {url}")

                def _fake_post(_url: str, _payload: dict[str, Any], timeout_s: float = 120.0) -> tuple[int, dict[str, Any]]:
                    return 200, {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

                def _fake_sse(_url: str, _payload: dict[str, Any], timeout_s: float = 120.0) -> dict[str, Any]:
                    return {"ok": True, "chunks": 2, "finish_reason": "stop", "saw_done": True, "error": None}

                with (
                    mock.patch.object(repro, "http_get_text", side_effect=_fake_get),
                    mock.patch.object(repro, "http_post_json", side_effect=_fake_post),
                    mock.patch.object(repro, "http_post_sse", side_effect=_fake_sse),
                    mock.patch.object(
                        repro.check_copies,
                        "check",
                        return_value={"ok": True, "copies_live": 1, "copies_expected": 1},
                    ),
                ):
                    ver = repro.run_verification(
                        v_spec,
                        router_url="http://127.0.0.1:18000",
                        replica_urls=["http://127.0.0.1:18100"],
                        workdir=wd,
                    )
                self.assertTrue(ver["ok"], ver)
                self.assertEqual(ver["router_stats"]["max_open_per_replica"], exp_mo)
                self.assertEqual(ver["router_stats"]["rejected_429"], exp_429)
                self.assertEqual(ver["router_stats"]["rejected_429_per_replica"], exp_429_rep)

        # 7. Live vendored router.py enforces max_open_per_replica=1 with HTTP 429 + Retry-After.
        router_path = REPRO_DIR / "runtime" / "router.py"
        spec = importlib.util.spec_from_file_location("vendored_router_cap429_test", router_path)
        assert spec is not None and spec.loader is not None
        router_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(router_mod)

        def _make_slow_handler(in_flight_ev: threading.Event, release_ev: threading.Event):
            class _SlowUpstream(http.server.BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def log_message(self, format: str, *args: Any) -> None:
                    return

                def do_GET(self) -> None:
                    if self.path == "/health":
                        self.send_response(200)
                        self.send_header("Content-Length", "2")
                        self.end_headers()
                        self.wfile.write(b"ok")
                        return
                    self.send_response(404)
                    self.end_headers()

                def do_POST(self) -> None:
                    n = int(self.headers.get("Content-Length", "0"))
                    _ = self.rfile.read(n)
                    in_flight_ev.set()
                    release_ev.wait(timeout=5.0)
                    body = json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}).encode(
                        "utf-8"
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            return _SlowUpstream

        class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        in_flight = threading.Event()
        release = threading.Event()
        stock_in_flight = threading.Event()
        stock_release = threading.Event()

        upstream = _ThreadedHTTPServer(("127.0.0.1", 0), _make_slow_handler(in_flight, release))
        up_port = upstream.server_address[1]
        threading.Thread(target=upstream.serve_forever, daemon=True).start()

        stock_upstream = _ThreadedHTTPServer(("127.0.0.1", 0), _make_slow_handler(stock_in_flight, stock_release))
        stock_up_port = stock_upstream.server_address[1]
        threading.Thread(target=stock_upstream.serve_forever, daemon=True).start()

        rt = router_mod.Router(
            [f"http://127.0.0.1:{up_port}"],
            policy="prefix",
            max_open_per_replica=1,
            stock_urls=[f"http://127.0.0.1:{stock_up_port}"],
        )
        rt.reps[0].ready = True
        rt.stock_reps[0].ready = True
        proxy = _ThreadedHTTPServer(("127.0.0.1", 0), router_mod.make_handler(rt))
        proxy_port = proxy.server_address[1]
        threading.Thread(target=proxy.serve_forever, daemon=True).start()

        try:
            first_status: list[int] = []

            def _send_req(payload: bytes, out: list[int]) -> None:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    out.append(resp.status)
                    _ = resp.read()

            # 7a. Primary-pool cap-429 increments both rejected_429 and rejected_429_per_replica.
            t1 = threading.Thread(
                target=_send_req,
                args=(b'{"messages":[{"role":"user","content":"hold"}]}', first_status),
                daemon=True,
            )
            t1.start()
            self.assertTrue(in_flight.wait(timeout=5.0), "first request did not reach slow upstream")

            req2 = urllib.request.Request(
                f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                data=b'{"messages":[{"role":"user","content":"overflow"}]}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req2, timeout=10)
            self.assertEqual(ctx.exception.code, 429)
            self.assertIsNotNone(ctx.exception.headers.get("Retry-After"))
            self.assertEqual(ctx.exception.headers.get("X-Serve-Pool"), "primary")
            ctx.exception.close()

            release.set()
            t1.join(timeout=5.0)
            self.assertEqual(first_status, [200])

            with urllib.request.urlopen(f"http://127.0.0.1:{proxy_port}/router/stats", timeout=5) as sresp:
                sdoc = json.loads(sresp.read().decode("utf-8"))
            self.assertEqual(sdoc["max_open_per_replica"], 1)
            self.assertEqual(sdoc["rejected_429"], 1)
            self.assertEqual(sdoc["rejected_429_per_replica"], 1)

            # 7b. Stock-fallback cap-429 increments rejected_429 ONLY (rejected_429_per_replica stays 1).
            stock_status: list[int] = []
            t_fb = threading.Thread(
                target=_send_req,
                args=(b'{"messages":[{"role":"user","content":"hold-fb"}],"logprobs":true}', stock_status),
                daemon=True,
            )
            t_fb.start()
            self.assertTrue(stock_in_flight.wait(timeout=5.0), "fallback request did not reach stock upstream")

            req_fb2 = urllib.request.Request(
                f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                data=b'{"messages":[{"role":"user","content":"overflow-fb"}],"logprobs":true}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_fb:
                urllib.request.urlopen(req_fb2, timeout=10)
            self.assertEqual(ctx_fb.exception.code, 429)
            self.assertIsNotNone(ctx_fb.exception.headers.get("Retry-After"))
            self.assertEqual(ctx_fb.exception.headers.get("X-Serve-Pool"), "stock")
            ctx_fb.exception.close()

            stock_release.set()
            t_fb.join(timeout=5.0)
            self.assertEqual(stock_status, [200])

            with urllib.request.urlopen(f"http://127.0.0.1:{proxy_port}/router/stats", timeout=5) as sresp2:
                sdoc2 = json.loads(sresp2.read().decode("utf-8"))
            self.assertEqual(sdoc2["rejected_429"], 2)
            self.assertEqual(sdoc2["rejected_429_per_replica"], 1)
        finally:
            release.set()
            stock_release.set()
            proxy.shutdown()
            proxy.server_close()
            upstream.shutdown()
            upstream.server_close()
            stock_upstream.shutdown()
            stock_upstream.server_close()

        # 7c. Refused primary -> re-pick all-at-cap (site 3) increments both rejected_429 and rejected_429_per_replica.
        in_flight_c = threading.Event()
        release_c = threading.Event()
        up_c = _ThreadedHTTPServer(("127.0.0.1", 0), _make_slow_handler(in_flight_c, release_c))
        up_c_port = up_c.server_address[1]
        threading.Thread(target=up_c.serve_forever, daemon=True).start()
        dead_port = _find_contiguous_free_ports(1)
        rt_c = router_mod.Router(
            [f"http://127.0.0.1:{up_c_port}", f"http://127.0.0.1:{dead_port}"],
            policy="prefix",
            max_open_per_replica=1,
        )
        rt_c.reps[0].ready = True
        rt_c.reps[1].ready = False
        proxy_c = _ThreadedHTTPServer(("127.0.0.1", 0), router_mod.make_handler(rt_c))
        proxy_c_port = proxy_c.server_address[1]
        threading.Thread(target=proxy_c.serve_forever, daemon=True).start()
        try:
            c_status: list[int] = []

            def _send_c(payload: bytes, out: list[int]) -> None:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{proxy_c_port}/v1/chat/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    out.append(resp.status)
                    _ = resp.read()

            tc1 = threading.Thread(
                target=_send_c,
                args=(b'{"messages":[{"role":"user","content":"hold-c"}]}', c_status),
                daemon=True,
            )
            tc1.start()
            self.assertTrue(in_flight_c.wait(timeout=5.0), "7c first request did not reach slow upstream")
            with rt_c.lock:
                rt_c.reps[1].ready = True

            req_c2 = urllib.request.Request(
                f"http://127.0.0.1:{proxy_c_port}/v1/chat/completions",
                data=b'{"messages":[{"role":"user","content":"refused-repick"}]}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_c:
                urllib.request.urlopen(req_c2, timeout=10)
            self.assertEqual(ctx_c.exception.code, 429)
            self.assertIsNotNone(ctx_c.exception.headers.get("Retry-After"))
            ctx_c.exception.close()
            self.assertFalse(rt_c.reps[1].ready, "dead replica should be marked down on refused connect")

            release_c.set()
            tc1.join(timeout=5.0)
            self.assertEqual(c_status, [200])

            with urllib.request.urlopen(f"http://127.0.0.1:{proxy_c_port}/router/stats", timeout=5) as sresp_c:
                sdoc_c = json.loads(sresp_c.read().decode("utf-8"))
            self.assertEqual(sdoc_c["rejected_429"], 1)
            self.assertEqual(sdoc_c["rejected_429_per_replica"], 1)
        finally:
            release_c.set()
            proxy_c.shutdown()
            proxy_c.server_close()
            up_c.shutdown()
            up_c.server_close()

        # 7d. Global max_open cap increments rejected_429 ONLY (rejected_429_per_replica stays 0).
        in_flight_d = threading.Event()
        release_d = threading.Event()
        up_d = _ThreadedHTTPServer(("127.0.0.1", 0), _make_slow_handler(in_flight_d, release_d))
        up_d_port = up_d.server_address[1]
        threading.Thread(target=up_d.serve_forever, daemon=True).start()
        rt_d = router_mod.Router(
            [f"http://127.0.0.1:{up_d_port}"],
            policy="prefix",
            max_open=1,
            max_open_per_replica=2,
        )
        rt_d.reps[0].ready = True
        proxy_d = _ThreadedHTTPServer(("127.0.0.1", 0), router_mod.make_handler(rt_d))
        proxy_d_port = proxy_d.server_address[1]
        threading.Thread(target=proxy_d.serve_forever, daemon=True).start()
        try:
            d_status: list[int] = []

            def _send_d(payload: bytes, out: list[int]) -> None:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{proxy_d_port}/v1/chat/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    out.append(resp.status)
                    _ = resp.read()

            td1 = threading.Thread(
                target=_send_d,
                args=(b'{"messages":[{"role":"user","content":"hold-global"}]}', d_status),
                daemon=True,
            )
            td1.start()
            self.assertTrue(in_flight_d.wait(timeout=5.0), "7d first request did not reach slow upstream")

            req_d2 = urllib.request.Request(
                f"http://127.0.0.1:{proxy_d_port}/v1/chat/completions",
                data=b'{"messages":[{"role":"user","content":"overflow-global"}]}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_d:
                urllib.request.urlopen(req_d2, timeout=10)
            self.assertEqual(ctx_d.exception.code, 429)
            self.assertIsNotNone(ctx_d.exception.headers.get("Retry-After"))
            ctx_d.exception.close()

            release_d.set()
            td1.join(timeout=5.0)
            self.assertEqual(d_status, [200])

            with urllib.request.urlopen(f"http://127.0.0.1:{proxy_d_port}/router/stats", timeout=5) as sresp_d:
                sdoc_d = json.loads(sresp_d.read().decode("utf-8"))
            self.assertEqual(sdoc_d["rejected_429"], 1)
            self.assertEqual(sdoc_d["rejected_429_per_replica"], 0)
        finally:
            release_d.set()
            proxy_d.shutdown()
            proxy_d.server_close()
            up_d.shutdown()
            up_d.server_close()

        # 7e. Wait-loop pick when unready replica returns ready already at cap (site 2) increments both counters.
        in_flight_e = threading.Event()
        release_e = threading.Event()
        up_e = _ThreadedHTTPServer(("127.0.0.1", 0), _make_slow_handler(in_flight_e, release_e))
        up_e_port = up_e.server_address[1]
        threading.Thread(target=up_e.serve_forever, daemon=True).start()
        rt_e = router_mod.Router(
            [f"http://127.0.0.1:{up_e_port}"],
            policy="prefix",
            max_open_per_replica=1,
            wait_ready_s=5.0,
        )
        rt_e.reps[0].ready = True
        proxy_e = _ThreadedHTTPServer(("127.0.0.1", 0), router_mod.make_handler(rt_e))
        proxy_e_port = proxy_e.server_address[1]
        threading.Thread(target=proxy_e.serve_forever, daemon=True).start()
        try:
            e_status: list[int] = []
            e_wait_err: list[tuple[int, str | None]] = []

            def _send_e(payload: bytes, out: list[int]) -> None:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{proxy_e_port}/v1/chat/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    out.append(resp.status)
                    _ = resp.read()

            def _send_e_expect_429() -> None:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{proxy_e_port}/v1/chat/completions",
                    data=b'{"messages":[{"role":"user","content":"wait-loop-cap"}]}',
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        e_wait_err.append((resp.status, resp.headers.get("Retry-After")))
                except urllib.error.HTTPError as exc:
                    e_wait_err.append((exc.code, exc.headers.get("Retry-After")))
                    exc.close()

            te1 = threading.Thread(
                target=_send_e,
                args=(b'{"messages":[{"role":"user","content":"hold-wait"}]}', e_status),
                daemon=True,
            )
            te1.start()
            self.assertTrue(in_flight_e.wait(timeout=5.0), "7e first request did not reach slow upstream")
            with rt_e.lock:
                rt_e.reps[0].ready = False

            te2 = threading.Thread(target=_send_e_expect_429, daemon=True)
            te2.start()
            deadline = time.monotonic() + 5.0
            entered_wait = False
            while time.monotonic() < deadline:
                with rt_e.lock:
                    if rt_e.pending >= 1:
                        entered_wait = True
                        break
                time.sleep(0.02)
            self.assertTrue(entered_wait, "7e second request did not enter wait_ready_s loop")

            with rt_e.lock:
                rt_e.reps[0].ready = True
            te2.join(timeout=5.0)
            self.assertEqual(len(e_wait_err), 1, "7e second request did not finish")
            self.assertEqual(e_wait_err[0][0], 429)
            self.assertIsNotNone(e_wait_err[0][1])

            release_e.set()
            te1.join(timeout=5.0)
            self.assertEqual(e_status, [200])

            with urllib.request.urlopen(f"http://127.0.0.1:{proxy_e_port}/router/stats", timeout=5) as sresp_e:
                sdoc_e = json.loads(sresp_e.read().decode("utf-8"))
            self.assertEqual(sdoc_e["rejected_429"], 1)
            self.assertEqual(sdoc_e["rejected_429_per_replica"], 1)
        finally:
            release_e.set()
            proxy_e.shutdown()
            proxy_e.server_close()
            up_e.shutdown()
            up_e.server_close()

        # 8. Direct vendored router.py CLI refuses negative --max-open-per-replica (rc=2, stderr mentions flag).
        free_port = _find_contiguous_free_ports(1)
        try:
            p_neg = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(router_path),
                    "--replicas",
                    "http://127.0.0.1:8100",
                    "--port",
                    str(free_port),
                    "--max-open-per-replica",
                    "-1",
                ],
                capture_output=True,
                text=True,
                timeout=5.0,
            )
        except subprocess.TimeoutExpired:
            self.fail("router.py did not refuse --max-open-per-replica -1 (started serving)")
        self.assertEqual(p_neg.returncode, 2, f"stdout={p_neg.stdout}\nstderr={p_neg.stderr}")
        self.assertIn("--max-open-per-replica", p_neg.stderr)
        self.assertIn("want >= 0", p_neg.stderr)

    def test_sglang_specpilot_nccl_ports_and_preflight_guard(self) -> None:
        # 1. SpecPilot 8x1 dry-run emits distinct --nccl-port values spaced by 10 away from HTTP ports.
        p_sp = _run_repro(["--build", "v1-specpilot-dflash2", "--dry-run", "--mock-8xh100"])
        self.assertEqual(p_sp.returncode, 0, p_sp.stderr)
        plan_sp = json.loads(p_sp.stdout)
        expected_8x1 = [8600 + 10 * i for i in range(8)]
        self.assertEqual(plan_sp["nccl_ports"], expected_8x1)
        for i, cmd in enumerate(plan_sp["docker_commands"]):
            self.assertEqual(cmd.count("--nccl-port"), 1)
            self.assertEqual(cmd[cmd.index("--nccl-port") + 1], str(expected_8x1[i]))

        # 2. Stock SGLang build emits distinct --nccl-port; vLLM build omits --nccl-port.
        p_sg = _run_repro(["--build", "v1-sglang100-candidate", "--allow-candidate", "--dry-run", "--mock-8xh100"])
        self.assertEqual(p_sg.returncode, 0, p_sg.stderr)
        plan_sg = json.loads(p_sg.stdout)
        self.assertEqual(plan_sg["nccl_ports"], expected_8x1)
        for i, cmd in enumerate(plan_sg["docker_commands"]):
            self.assertEqual(cmd.count("--nccl-port"), 1)
            self.assertEqual(cmd[cmd.index("--nccl-port") + 1], str(expected_8x1[i]))

        p_vllm = _run_repro(["--build", "v1-current", "--dry-run", "--mock-8xh100"])
        self.assertEqual(p_vllm.returncode, 0, p_vllm.stderr)
        plan_vllm = json.loads(p_vllm.stdout)
        self.assertEqual(plan_vllm["nccl_ports"], [None, None, None, None])
        for cmd in plan_vllm["docker_commands"]:
            self.assertNotIn("--nccl-port", cmd)

        # 3. Hybrid SpecPilot + vLLM stock-fallback sets --nccl-port only on SpecPilot replicas.
        p_hyb = _run_repro(
            [
                "--build",
                "v1-specpilot-dflash2",
                "--stock-fallback-replicas",
                "1",
                "--dry-run",
                "--mock-8xh100",
            ]
        )
        self.assertEqual(p_hyb.returncode, 0, p_hyb.stderr)
        plan_hyb = json.loads(p_hyb.stdout)
        self.assertEqual(plan_hyb["nccl_ports"], [*expected_8x1[:7], None])
        for i in range(7):
            cmd = plan_hyb["docker_commands"][i]
            self.assertEqual(cmd[cmd.index("--nccl-port") + 1], str(expected_8x1[i]))
        self.assertNotIn("--nccl-port", plan_hyb["docker_commands"][7])

        # 4. Disjoint GPU subsets on the same base_port receive disjoint --nccl-port ranges.
        p_lo = _run_repro(
            [
                "--build",
                "v1-specpilot-dflash2",
                "--tp",
                "2",
                "--copies",
                "2",
                "--gpus",
                "0-3",
                "--dry-run",
                "--mock-8xh100",
            ]
        )
        p_hi = _run_repro(
            [
                "--build",
                "v1-specpilot-dflash2",
                "--tp",
                "2",
                "--copies",
                "2",
                "--gpus",
                "4-7",
                "--dry-run",
                "--mock-8xh100",
            ]
        )
        self.assertEqual(p_lo.returncode, 0, p_lo.stderr)
        self.assertEqual(p_hi.returncode, 0, p_hi.stderr)
        nccl_lo = json.loads(p_lo.stdout)["nccl_ports"]
        nccl_hi = json.loads(p_hi.stdout)["nccl_ports"]
        self.assertEqual(nccl_lo, [8600, 8620])
        self.assertEqual(nccl_hi, [8640, 8660])
        self.assertTrue(set(nccl_lo).isdisjoint(set(nccl_hi)))

        # 5. Stale fixed --nccl-port in extra_engine_args is stripped so per-replica port wins.
        for bname in ("v1-specpilot-dflash2", "v1-sglang100-candidate"):
            _, bspec = repro.load_and_validate_build(
                REPRO_DIR / "best_build.json",
                bname,
                allow_candidate=(bname == "v1-sglang100-candidate"),
            )
            bspec["extra_engine_args"] = [
                *list(bspec.get("extra_engine_args") or []),
                "--nccl-port",
                "36000",
                "--nccl-port=36001",
            ]
            srv = {"port": 8102, "gpus": [2], "cuda_visible_devices": "2", "docker_pin_args": [], "docker_env": {}}
            cmd = repro.build_engine_container_cmd(
                bspec,
                srv,
                replica_idx=2,
                container_name="q38-nccl-strip",
                weights_host_dir=Path("/tmp/w"),
                drafter_host_dir=(Path("/tmp/d") if bspec["engine"] == "specpilot" else None),
                use_pin=False,
            )
            self.assertEqual(cmd.count("--nccl-port"), 1)
            self.assertEqual(cmd[cmd.index("--nccl-port") + 1], "8620")
            self.assertNotIn("36000", cmd)
            self.assertNotIn("--nccl-port=36001", cmd)

        # 6. validate_fleet_ports enforces range, distinct HTTP, collision, and >=10 spacing guards.
        req_ports = repro.validate_fleet_ports(8000, [8100, 8101], [8600, 8610])
        self.assertEqual(req_ports, [8000, 8100, 8101, 8600, 8601, 8610, 8611])
        with self.assertRaisesRegex(ValueError, "router_port"):
            repro.validate_fleet_ports(0, [8100], [8600])
        with self.assertRaisesRegex(ValueError, "replica port"):
            repro.validate_fleet_ports(8000, [70000], [8600])
        with self.assertRaisesRegex(ValueError, "duplicate or colliding HTTP port"):
            repro.validate_fleet_ports(8100, [8100, 8101], [8600, 8610])
        with self.assertRaisesRegex(ValueError, "duplicate or colliding HTTP port"):
            repro.validate_fleet_ports(8000, [8100, 8100], [8600, 8610])
        with self.assertRaisesRegex(ValueError, "65535"):
            repro.validate_fleet_ports(8000, [8100], [65535])
        with self.assertRaisesRegex(ValueError, "collides with HTTP port"):
            repro.validate_fleet_ports(8601, [8100], [8600])
        with self.assertRaisesRegex(ValueError, "too close to HTTP port"):
            repro.validate_fleet_ports(8000, [8100, 8102], [8103, 8600])
        with self.assertRaisesRegex(ValueError, "too close to --nccl-port"):
            repro.validate_fleet_ports(8000, [8100, 8101], [36000, 36000])
        with self.assertRaisesRegex(ValueError, "too close to --nccl-port"):
            repro.validate_fleet_ports(8000, [8100, 8101], [8600, 8602])
        with self.assertRaisesRegex(ValueError, "slot_idx"):
            repro.replica_nccl_port(8100, -1)
        with self.assertRaisesRegex(ValueError, "65535"):
            repro.replica_nccl_port(65035, 0)

        # Dry-run CLI refuses a router port that collides with computed --nccl-port.
        p_col = _run_repro(
            [
                "--build",
                "v1-specpilot-dflash2",
                "--port",
                "8600",
                "--base-port",
                "8100",
                "--dry-run",
                "--mock-8xh100",
            ]
        )
        self.assertNotEqual(p_col.returncode, 0)
        self.assertIn("--nccl-port", p_col.stderr)

        # 7. run_live preflight checks real nccl_port and nccl_port+1 before touching Docker/weights.
        mock_topo = repro.pin_plan.discover_topology(mock_8xh100=True)

        def _fake_subproc_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            if cmd[:2] == ["docker", "info"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="27.0.0\n", stderr="")
            if cmd and cmd[0] == "nvidia-smi":
                return subprocess.CompletedProcess(cmd, 0, stdout="0, NVIDIA H100, 81559 MiB\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        def _find_free_live_quad() -> tuple[int, int, int]:
            for _ in range(16):
                cand = _find_contiguous_free_ports(2)
                rp_c, bp_c = cand, cand + 1
                np_c = repro.replica_nccl_port(bp_c, 0)
                if all(repro.check_port_free(p) for p in (rp_c, bp_c, np_c, np_c + 1)):
                    return rp_c, bp_c, np_c
            self.fail("could not allocate free (router, replica, nccl, nccl+1) port quad")

        for offset in (0, 1):
            r_port, b_port, target_nccl = _find_free_live_quad()
            block_port = target_nccl + offset
            blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            blocker.bind(("0.0.0.0", block_port))
            blocker.listen(1)
            try:
                _, live_spec = repro.load_and_validate_build(
                    REPRO_DIR / "best_build.json",
                    "v1-specpilot-dflash2",
                    copies_override=1,
                    tp_override=1,
                    port_override=r_port,
                    base_port_override=b_port,
                )
                with tempfile.TemporaryDirectory() as td:
                    wd = Path(td) / "work"
                    with (
                        mock.patch.object(repro.pin_plan, "discover_topology", return_value=mock_topo),
                        mock.patch.object(repro.shutil, "which", return_value="/usr/bin/fake"),
                        mock.patch.object(repro.subprocess, "run", side_effect=_fake_subproc_run),
                        mock.patch.object(repro, "ensure_docker_image") as m_img,
                        mock.patch.object(repro, "stage_weights") as m_stage,
                    ):
                        with self.assertRaisesRegex(RuntimeError, rf"already in use.*{block_port}"):
                            repro.run_live(
                                "v1-specpilot-dflash2",
                                live_spec,
                                vendored_sha={},
                                source="local",
                                workdir=wd,
                                weights_dir=Path(td),
                                drafter_dir=Path(td),
                                weights_url=None,
                                drafter_url=None,
                                specpilot_tree=None,
                                specpilot_venv=None,
                                gpus_spec="0",
                                use_pin=False,
                                keep_running=False,
                                replace_running=False,
                                skip_verify=True,
                                allow_greedy_only=False,
                            )
                        m_img.assert_not_called()
                        m_stage.assert_not_called()
            finally:
                blocker.close()

        # 8. run_live with free ports launches --nccl-port and records (nccl, nccl+1) in fleet_state & receipt.
        r_port, b_port, expected_nccl = _find_free_live_quad()
        _, live_spec_ok = repro.load_and_validate_build(
            REPRO_DIR / "best_build.json",
            "v1-specpilot-dflash2",
            copies_override=1,
            tp_override=1,
            port_override=r_port,
            base_port_override=b_port,
        )
        seen_cmds: list[list[str]] = []
        seen_state_ports: list[list[int]] = []

        class _FakeProc:
            def __init__(self, pid: int) -> None:
                self.pid = pid
                self.returncode: int | None = None

            def poll(self) -> int | None:
                return self.returncode

            def wait(self, timeout: float | None = None) -> int:
                self.returncode = 0
                return 0

        def _fake_popen(cmd: list[str], **_kwargs: Any) -> _FakeProc:
            seen_cmds.append(list(cmd))
            return _FakeProc(91000 + len(seen_cmds))

        real_write_state = repro.write_fleet_state

        def _wrap_write_state(workdir: Path, **kwargs: Any) -> Path:
            seen_state_ports.append(list(kwargs["ports"]))
            return real_write_state(workdir, **kwargs)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            wd = td_p / "work"
            staged = td_p / "weights"
            staged_drafter = td_p / "drafter"
            staged.mkdir()
            staged_drafter.mkdir()
            (staged / "config.json").write_text("{}\n", encoding="utf-8")
            (staged_drafter / "config.json").write_text("{}\n", encoding="utf-8")
            with (
                mock.patch.object(repro.pin_plan, "discover_topology", return_value=mock_topo),
                mock.patch.object(repro.shutil, "which", return_value="/usr/bin/fake"),
                mock.patch.object(repro.subprocess, "run", side_effect=_fake_subproc_run),
                mock.patch.object(repro, "ensure_docker_image", return_value=None),
                mock.patch.object(repro, "stage_weights", return_value=(staged, staged_drafter)),
                mock.patch.object(repro, "wait_replicas_ready", return_value=None),
                mock.patch.object(repro, "wait_ready", return_value=0.1),
                mock.patch.object(repro, "terminate_process_group", return_value=None),
                mock.patch.object(repro, "write_fleet_state", side_effect=_wrap_write_state),
                mock.patch.object(repro.subprocess, "Popen", side_effect=_fake_popen),
            ):
                receipt = repro.run_live(
                    "v1-specpilot-dflash2",
                    live_spec_ok,
                    vendored_sha={},
                    source="local",
                    workdir=wd,
                    weights_dir=staged,
                    drafter_dir=staged_drafter,
                    weights_url=None,
                    drafter_url=None,
                    specpilot_tree=None,
                    specpilot_venv=None,
                    gpus_spec="0",
                    use_pin=False,
                    keep_running=False,
                    replace_running=False,
                    skip_verify=True,
                    allow_greedy_only=False,
                )
        self.assertEqual(receipt["nccl_ports"], [expected_nccl])
        self.assertEqual(seen_cmds[0][seen_cmds[0].index("--nccl-port") + 1], str(expected_nccl))
        self.assertTrue(seen_state_ports)
        for ports_recorded in seen_state_ports:
            self.assertEqual(ports_recorded, [r_port, b_port, expected_nccl, expected_nccl + 1])


    def test_preflight_live_non_router_port_wildcard_host_guard(self) -> None:
        """Non-router ports must be preflight-checked on 0.0.0.0 even when router.host is 127.0.0.1."""
        import socket

        def _fake_subproc_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            if cmd[:2] == ["docker", "info"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="27.0.0\n", stderr="")
            if cmd and cmd[0] == "nvidia-smi":
                return subprocess.CompletedProcess(cmd, 0, stdout="0, NVIDIA H100, 81559 MiB\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        def _find_free_pair() -> tuple[int, int]:
            for _ in range(16):
                cand = _find_contiguous_free_ports(2)
                if repro.check_port_free(cand, host="0.0.0.0") and repro.check_port_free(cand + 1, host="0.0.0.0"):
                    return cand, cand + 1
            self.fail("could not allocate free (router, replica) port pair")

        # 1. Replica port held on 0.0.0.0 or 127.0.0.2 (non-127.0.0.1 interface) must fail preflight_live
        #    even though router.host is 127.0.0.1. Binding 127.0.0.2 leaves 127.0.0.1 bindable, so checking
        #    only router.host would miss the conflict and fail late when Docker binds 0.0.0.0:<replica_port>.
        for bind_host in ("0.0.0.0", "127.0.0.2"):
            r_port, b_port = _find_free_pair()
            _, spec = repro.load_and_validate_build(
                REPRO_DIR / "best_build.json",
                "v1-current",
                copies_override=1,
                tp_override=1,
                port_override=r_port,
                base_port_override=b_port,
            )
            self.assertEqual(spec["router"]["host"], "127.0.0.1")
            blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            blocker.bind((bind_host, b_port))
            blocker.listen(1)
            try:
                if bind_host == "127.0.0.2":
                    self.assertTrue(
                        repro.check_port_free(b_port, host="127.0.0.1"),
                        "sanity: 127.0.0.2 bind should leave 127.0.0.1 free",
                    )
                    self.assertFalse(
                        repro.check_port_free(b_port, host="0.0.0.0"),
                        "sanity: 127.0.0.2 bind must block 0.0.0.0",
                    )
                with tempfile.TemporaryDirectory() as td:
                    with (
                        mock.patch.object(repro.shutil, "which", return_value="/usr/bin/fake"),
                        mock.patch.object(repro.subprocess, "run", side_effect=_fake_subproc_run),
                    ):
                        with self.assertRaisesRegex(RuntimeError, rf"already in use.*{b_port}"):
                            repro.preflight_live(spec, Path(td) / "work", "local", [r_port, b_port])
            finally:
                blocker.close()

        # 2. Router port respects router.host=127.0.0.1 (127.0.0.2 does not block router; 127.0.0.1 does).
        r_port, b_port = _find_free_pair()
        _, spec = repro.load_and_validate_build(
            REPRO_DIR / "best_build.json",
            "v1-current",
            copies_override=1,
            tp_override=1,
            port_override=r_port,
            base_port_override=b_port,
        )
        blocker_alt = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        blocker_alt.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        blocker_alt.bind(("127.0.0.2", r_port))
        blocker_alt.listen(1)
        try:
            with tempfile.TemporaryDirectory() as td:
                with (
                    mock.patch.object(repro.shutil, "which", return_value="/usr/bin/fake"),
                    mock.patch.object(repro.subprocess, "run", side_effect=_fake_subproc_run),
                ):
                    info = repro.preflight_live(spec, Path(td) / "work", "local", [r_port, b_port])
                    self.assertEqual(info["ports_checked"], [r_port, b_port])
        finally:
            blocker_alt.close()

        blocker_lo = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        blocker_lo.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        blocker_lo.bind(("127.0.0.1", r_port))
        blocker_lo.listen(1)
        try:
            with tempfile.TemporaryDirectory() as td:
                with (
                    mock.patch.object(repro.shutil, "which", return_value="/usr/bin/fake"),
                    mock.patch.object(repro.subprocess, "run", side_effect=_fake_subproc_run),
                ):
                    with self.assertRaisesRegex(RuntimeError, rf"already in use.*{r_port}"):
                        repro.preflight_live(spec, Path(td) / "work", "local", [r_port, b_port])
        finally:
            blocker_lo.close()

    def test_router_vendored_stale_homes_ttl_and_idle_reset(self) -> None:
        """Vendored router.py carries least-homes stale-home TTL, idle-cohort reset, and CLI guards."""
        import contextlib
        import importlib

        sys.path.insert(0, str(REPRO_DIR / "runtime"))
        try:
            router = importlib.import_module("router")
        finally:
            if sys.path and sys.path[0] == str(REPRO_DIR / "runtime"):
                sys.path.pop(0)

        self.assertEqual(router.DEFAULT_HOME_TTL_S, 600.0)
        self.assertEqual(router.DEFAULT_STALE_KEEP_BLOCKS, 16)
        self.assertEqual(router.DEFAULT_HOME_IDLE_RESET_S, 5.0)

        # 1. Fail-closed CLI validation for --home-ttl-s and --home-idle-reset-s.
        base_argv = ["--replicas", "http://127.0.0.1:8100", "--policy", "least-homes"]
        for bad_flag, bad_val in [
            ("--home-ttl-s", "-1"),
            ("--home-ttl-s", "nan"),
            ("--home-ttl-s", "inf"),
            ("--home-idle-reset-s", "-0.5"),
            ("--home-idle-reset-s", "nan"),
            ("--home-idle-reset-s", "inf"),
        ]:
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                rc = router.main(base_argv + [bad_flag, bad_val])
            self.assertEqual(rc, 2, f"expected rc=2 for {bad_flag}={bad_val}")
            self.assertIn(bad_flag, buf.getvalue())

        # 2. Deterministic clock: idle-cohort reset clears homes while keeping warm prefix blocks.
        now = [100.0]
        rt = router.Router(
            ["http://127.0.0.1:8100", "http://127.0.0.1:8102"],
            policy="least-homes",
            balance=12,
            block=64,
            min_match=2,
            home_ttl_s=30.0,
            home_idle_reset_s=5.0,
        )
        rt._clock = lambda: now[0]
        for r in rt.reps:
            r.ready = True

        st0 = rt.stats()
        self.assertEqual(st0["home_ttl_s"], 30.0)
        self.assertEqual(st0["home_idle_reset_s"], 5.0)

        def _req(tag: str) -> dict:
            return {"messages": [{"role": "user", "content": f"conv-{tag}-" + ("x" * 160)}]}

        r0, _, _, _ = rt.pick_with_work(_req("a"))
        r1, _, _, _ = rt.pick_with_work(_req("b"))
        self.assertIsNotNone(r0)
        self.assertIsNotNone(r1)
        self.assertNotEqual(r0.url, r1.url)
        rt.done(r0)
        rt.done(r1)
        self.assertEqual(sum(len(r.homes) for r in rt.reps), 2)
        self.assertTrue(all(len(r.blocks) >= 2 for r in rt.reps))

        # Before 5.0s idle threshold, homes remain intact.
        now[0] = 104.0
        rt.stats()
        self.assertEqual(sum(len(r.homes) for r in rt.reps), 2)

        # After >=5.0s full-pool idle gap, homes clear while warm prefix blocks stay.
        now[0] = 106.0
        rt.stats()
        self.assertEqual(sum(len(r.homes) for r in rt.reps), 0)
        self.assertTrue(all(len(r.blocks) >= 2 for r in rt.reps))

        # 3. Stale-hit skew guard: after idle reset, if replica 0 already holds 2 active homes
        # while replica 1 holds 0, a stale block hit for conv-a (on r0) spills to r1 (>low_homes+1).
        target_r0 = r0
        other_r1 = r1
        target_r0.remember_home("fresh-h1", now[0])
        target_r0.remember_home("fresh-h2", now[0])
        picked, _, _, _ = rt.pick_with_work(_req("a"))
        self.assertEqual(picked.url, other_r1.url)
        rt.done(picked)

        # 4. Per-home TTL expiry in isolation (idle-cohort reset disabled).
        now[0] = 200.0
        rt_ttl = router.Router(
            ["http://127.0.0.1:8100", "http://127.0.0.1:8102"],
            policy="least-homes",
            balance=12,
            block=64,
            min_match=2,
            home_ttl_s=30.0,
            home_idle_reset_s=0.0,
        )
        rt_ttl._clock = lambda: now[0]
        for r in rt_ttl.reps:
            r.ready = True

        ra, _, _, _ = rt_ttl.pick_with_work(_req("old"))
        rt_ttl.done(ra)
        now[0] = 220.0
        rb, _, _, _ = rt_ttl.pick_with_work(_req("new"))
        rt_ttl.done(rb)
        # At t=235.0: old (t=200.0, age 35s > 30s) expires; new (t=220.0, age 15s <= 30s) stays.
        now[0] = 235.0
        rt_ttl.stats()
        self.assertEqual(len(ra.homes), 0)
        self.assertEqual(len(rb.homes), 1)

    def test_vllm_gmu_default_unset_override_validation_and_parity(self) -> None:
        # 1. All four vLLM builds default to gpu_memory_utilization=None (omitting --gpu-memory-utilization
        # to preserve vLLM's full KV pool) and set --allowed-media-domains none.invalid + offline/telemetry env.
        vllm_builds = [
            ("v1-current", []),
            ("v1-vllm-tp2-dflash2", []),
            ("v1-rollback", []),
            ("v1-vllm035-candidate", ["--allow-candidate"]),
        ]
        for bname, extra_cli in vllm_builds:
            with self.subTest(vllm_default=bname):
                p = _run_repro(["--build", bname, *extra_cli, "--dry-run", "--mock-8xh100"])
                self.assertEqual(p.returncode, 0, p.stderr)
                plan = json.loads(p.stdout)
                cmd0 = plan["docker_commands"][0]
                self.assertFalse(
                    any(a == "--gpu-memory-utilization" or a.startswith("--gpu-memory-utilization=") for a in cmd0),
                    cmd0,
                )
                self.assertIsNone(plan["gpu_memory_utilization"])
                self.assertEqual(cmd0[cmd0.index("--allowed-media-domains") + 1], "none.invalid")
                self.assertIn("VLLM_USAGE_STATS_DISABLED=1", cmd0)
                self.assertIn("HF_DATASETS_OFFLINE=1", cmd0)

        # 2. Explicit CLI --gpu-memory-utilization overrides emit the flag cleanly on vLLM & SpecPilot.
        for gmu_str, expected in (("0.95", 0.95), ("1.0", 1.0)):
            with self.subTest(vllm_override=gmu_str):
                p = _run_repro(
                    ["--build", "v1-current", "--gpu-memory-utilization", gmu_str, "--dry-run", "--mock-8xh100"]
                )
                self.assertEqual(p.returncode, 0, p.stderr)
                plan = json.loads(p.stdout)
                self.assertEqual(plan["gpu_memory_utilization"], expected)
                cmd0 = plan["docker_commands"][0]
                self.assertEqual(cmd0.count("--gpu-memory-utilization"), 1)
                self.assertEqual(cmd0[cmd0.index("--gpu-memory-utilization") + 1], str(expected))

        p_sp = _run_repro(
            ["--build", "v1-specpilot-dflash2", "--gpu-memory-utilization", "0.88", "--dry-run", "--mock-8xh100"]
        )
        self.assertEqual(p_sp.returncode, 0, p_sp.stderr)
        sp_plan = json.loads(p_sp.stdout)
        self.assertEqual(sp_plan["gpu_memory_utilization"], 0.88)
        sp_cmd0 = sp_plan["docker_commands"][0]
        self.assertEqual(sp_cmd0[sp_cmd0.index("--mem-fraction-static") + 1], "0.88")
        self.assertIn("HF_DATASETS_OFFLINE=1", sp_cmd0)
        self.assertNotIn("VLLM_USAGE_STATS_DISABLED=1", sp_cmd0)

        # 3. Override strips duplicate --gpu-memory-utilization from extra_engine_args (both flag forms),
        # and VLLM_USAGE_STATS_DISABLED defaults to 1 even on custom manifests with empty engine_env
        # while remaining overridable via --env.
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "manifest.json"
            raw = json.loads((REPRO_DIR / "best_build.json").read_text(encoding="utf-8"))
            raw["builds"]["v1-current"]["extra_engine_args"].extend(
                ["--gpu-memory-utilization", "0.85", "--gpu-memory-utilization=0.82"]
            )
            raw["builds"]["v1-current"]["engine_env"] = {}
            mpath.write_text(json.dumps(raw), encoding="utf-8")

            p_dedup = _run_repro(
                [
                    "--manifest",
                    str(mpath),
                    "--build",
                    "v1-current",
                    "--gpu-memory-utilization",
                    "0.93",
                    "--dry-run",
                    "--mock-8xh100",
                ]
            )
            self.assertEqual(p_dedup.returncode, 0, p_dedup.stderr)
            dplan = json.loads(p_dedup.stdout)
            dcmd0 = dplan["docker_commands"][0]
            self.assertEqual(dcmd0.count("--gpu-memory-utilization"), 1)
            self.assertEqual(dcmd0[dcmd0.index("--gpu-memory-utilization") + 1], "0.93")
            self.assertFalse(any(a.startswith("--gpu-memory-utilization=") for a in dcmd0), dcmd0)
            self.assertIn("VLLM_USAGE_STATS_DISABLED=1", dcmd0)

            p_env_ovr = _run_repro(
                [
                    "--manifest",
                    str(mpath),
                    "--build",
                    "v1-current",
                    "--env",
                    "VLLM_USAGE_STATS_DISABLED=0",
                    "--dry-run",
                    "--mock-8xh100",
                ]
            )
            self.assertEqual(p_env_ovr.returncode, 0, p_env_ovr.stderr)
            ecmd0 = json.loads(p_env_ovr.stdout)["docker_commands"][0]
            self.assertIn("VLLM_USAGE_STATS_DISABLED=0", ecmd0)
            self.assertNotIn("VLLM_USAGE_STATS_DISABLED=1", ecmd0)

        # 4. Fail-closed CLI rejection for out-of-range / non-finite / malformed values.
        for bad_cli in ("0", "0.0", "-0.1", "1.01", "nan", "inf", "-inf", "abc"):
            with self.subTest(bad_cli=bad_cli):
                p_bad = _run_repro(
                    ["--build", "v1-current", "--gpu-memory-utilization", bad_cli, "--dry-run", "--mock-8xh100"]
                )
                self.assertEqual(p_bad.returncode, 2, (bad_cli, p_bad.stdout, p_bad.stderr))
                self.assertIn("gpu-memory-utilization", p_bad.stderr.lower())

        # 5. Fail-closed manifest validation for bool, non-numeric, out-of-range, and None on SpecPilot/SGLang.
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "bad_manifest.json"
            base_raw = json.loads((REPRO_DIR / "best_build.json").read_text(encoding="utf-8"))
            for bad_val in (True, False, "bad", 0, 0.0, -0.2, 1.05):
                with self.subTest(bad_manifest_vllm=bad_val):
                    raw_i = json.loads(json.dumps(base_raw))
                    raw_i["builds"]["v1-current"]["gpu_memory_utilization"] = bad_val
                    mpath.write_text(json.dumps(raw_i), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        repro.load_and_validate_build(mpath, "v1-current")
                    p_bm = _run_repro(["--manifest", str(mpath), "--build", "v1-current", "--dry-run", "--mock-8xh100"])
                    self.assertEqual(p_bm.returncode, 2, p_bm.stderr)
                    self.assertIn("gpu-memory-utilization", p_bm.stderr.lower())

            for non_vllm, extra in (
                ("v1-specpilot-dflash2", []),
                ("v1-sglang100-candidate", ["--allow-candidate"]),
            ):
                with self.subTest(none_forbidden_on=non_vllm):
                    raw_n = json.loads(json.dumps(base_raw))
                    raw_n["builds"][non_vllm]["gpu_memory_utilization"] = None
                    mpath.write_text(json.dumps(raw_n), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        repro.load_and_validate_build(mpath, non_vllm, allow_candidate=True)
                    p_bn = _run_repro(
                        ["--manifest", str(mpath), "--build", non_vllm, *extra, "--dry-run", "--mock-8xh100"]
                    )
                    self.assertEqual(p_bn.returncode, 2, p_bn.stderr)
                    self.assertIn("gpu-memory-utilization", p_bn.stderr.lower())

        # 6. SpecPilot stock fallback keeps v1-rollback vLLM replica without --gpu-memory-utilization.
        _, fb_spec = repro.load_and_validate_build(
            REPRO_DIR / "best_build.json",
            "v1-specpilot-dflash2",
            stock_fallback_replicas=1,
        )
        self.assertEqual(fb_spec["gpu_memory_utilization"], 0.92)
        self.assertIsNone(fb_spec["_fallback_spec"]["gpu_memory_utilization"])
        fb_plan = repro.build_dry_run_plan(
            "v1-specpilot-dflash2",
            fb_spec,
            vendored_sha=repro.verify_vendored_runtime(),
            workdir=Path("/tmp/repro-gmu-fb-plan"),
            weights_dir=None,
            drafter_dir=None,
            specpilot_tree=None,
            specpilot_venv=None,
            use_pin=True,
            mock_8xh100=True,
            mock_gpus=None,
            allow_greedy_only=False,
        )
        self.assertEqual(fb_plan["replica_roles"], ["specpilot"] * 7 + ["stock-fallback"])
        fb_vllm_cmd = fb_plan["docker_commands"][-1]
        self.assertFalse(
            any(a == "--gpu-memory-utilization" or a.startswith("--gpu-memory-utilization=") for a in fb_vllm_cmd),
            fb_vllm_cmd,
        )
        self.assertEqual(fb_vllm_cmd[fb_vllm_cmd.index("--allowed-media-domains") + 1], "none.invalid")
        self.assertIn("VLLM_USAGE_STATS_DISABLED=1", fb_vllm_cmd)

    def test_revendored_runtime_scale_common_router_v1_integration(self) -> None:
        """Re-vendored runtime/scale.py, common.py, router.py work without worldstate and enforce v1 invariants."""
        rt_dir = str(REPRO_DIR / "runtime")
        script = r"""
import json, os, sys
rt_dir = sys.argv[1]
sys.path.insert(0, rt_dir)
import common, router, scale

# 1. scale.py: ROUTER_POLICIES and check_block validation for least-homes + numeric guards.
assert "prefix-work" in scale.ROUTER_POLICIES and "least-homes" in scale.ROUTER_POLICIES, scale.ROUTER_POLICIES
base_blk = {
    "lb": {"servers": 4, "x": 3.5, "source": "measured-lb-row"},
    "start_s": {"warm": 10, "cold": 30, "source": "measured-start-row"},
}
rp_ok = {
    "policy": "least-homes",
    "source": "measured-lb-row",
    "balance": 12,
    "max_open": 0,
    "max_open_per_replica": 20,
    "block_chars": 512,
    "min_match_blocks": 2,
    "home_ttl_s": 300.0,
    "home_idle_reset_s": 60.0,
}
errs_ok = scale.check_block({**base_blk, "router_policy": rp_ok})
assert errs_ok == [], errs_ok
for bad_field, bad_val in (
    ("policy", "bogus-policy"),
    ("balance", -1),
    ("max_open_per_replica", -5),
    ("min_match_blocks", 0),
    ("home_ttl_s", -1.0),
    ("home_idle_reset_s", float("nan")),
):
    bad = dict(rp_ok)
    bad[bad_field] = bad_val
    errs = scale.check_block({**base_blk, "router_policy": bad})
    assert errs, f"expected error for {bad_field}={bad_val!r}"

# 2. common.py: engine_env defaults TORCHINDUCTOR_FX_GRAPH_CACHE=1 & AUTOGRAD_CACHE=1 and honors opt-out.
env_def = common.engine_env({"launch": {}}, {"env": {}})
assert env_def["TORCHINDUCTOR_FX_GRAPH_CACHE"] == "1", env_def
assert env_def["TORCHINDUCTOR_AUTOGRAD_CACHE"] == "1", env_def
env_off = common.engine_env({"launch": {}}, {"env": {"TORCHINDUCTOR_FX_GRAPH_CACHE": "0", "TORCHINDUCTOR_AUTOGRAD_CACHE": "0"}})
assert env_off["TORCHINDUCTOR_FX_GRAPH_CACHE"] == "0"
assert env_off["TORCHINDUCTOR_AUTOGRAD_CACHE"] == "0"

# 3. router.py: optional worldstate import absent cleanly; uses customer-safe SERVE_WORLDSTATE env var.
assert getattr(router, "worldstate", None) is None
with open(os.path.join(rt_dir, "router.py"), encoding="utf-8") as _f:
    rt_src = _f.read()
assert "SERVE_WORLDSTATE" in rt_src

# 4. router.py load(): excludes weight==0 and role=='prefill', includes partial-weight canary, clamps eff_per.
rt_load = router.Router(
    ["http://127.0.0.1:9001", "http://127.0.0.1:9002", "http://127.0.0.1:9003", "http://127.0.0.1:9004"],
    policy="least-homes",
    per_server=32,
    max_open_per_replica=20,
    lo=1,
    hi=8,
)
for rep in rt_load.reps:
    rep.ready = True
rt_load.reps[0].weight = 1.0
rt_load.reps[0].open = 5
rt_load.reps[1].weight = 0.0   # drained replica excluded
rt_load.reps[1].open = 9
rt_load.reps[2].weight = 1.0
rt_load.reps[2].role = "prefill"  # prefill replica excluded
rt_load.reps[2].open = 7
rt_load.reps[3].weight = 0.5   # partial-weight canary included
rt_load.reps[3].open = 3
ld = rt_load.load()
assert ld["servers_ready"] == 2, ld
assert ld["total"] == 8, ld
assert ld["per_server_users"] == 20, ld

# 5. router.py pick_with_work(): pre-cap 429 does not burn partial-weight credit; all-partial fleet under cap serves.
rt_cap = router.Router(
    ["http://127.0.0.1:9101", "http://127.0.0.1:9102"],
    policy="round-robin",
    max_open_per_replica=1,
)
for rep in rt_cap.reps:
    rep.ready = True
rt_cap.reps[0].weight = 1.0
rt_cap.reps[0].open = 1
rt_cap.reps[1].weight = 0.5
rt_cap.reps[1].credit = 0.5
rt_cap.reps[1].open = 1
r_none, _, _, work_cap = rt_cap.pick_with_work({"messages": [{"role": "user", "content": "hi"}]})
assert r_none is None and work_cap == -1
assert rt_cap.reps[1].credit == 0.5, f"canary credit burned at cap: {rt_cap.reps[1].credit}"

rt_part = router.Router(
    ["http://127.0.0.1:9201", "http://127.0.0.1:9202"],
    policy="round-robin",
    max_open_per_replica=1,
)
for rep in rt_part.reps:
    rep.ready = True
    rep.weight = 0.5
rt_part.reps[0].credit = 0.6
rt_part.reps[1].credit = 0.0
rt_part.reps[0].open = 1
rt_part.reps[1].open = 0
r_ok, _, _, _ = rt_part.pick_with_work({"messages": [{"role": "user", "content": "hi"}]})
assert r_ok is rt_part.reps[1], f"expected under-cap partial replica, got {r_ok}"

# 6. router.py P/D least-homes isolation + set_role / apply_roles home clear.
clock_t = [100.0]
rt_pd = router.Router(
    ["http://127.0.0.1:9301", "http://127.0.0.1:9302"],
    policy="least-homes",
    block=16,
    min_match=1,
    balance=12,
    home_ttl_s=300.0,
    clock=lambda: clock_t[0],
)
for rep in rt_pd.reps:
    rep.ready = True
rt_pd.reps[0].role = "prefill"
rt_pd.reps[1].role = "decode"
body = {"messages": [{"role": "user", "content": "shared-prefix-block-0123456789abcdef"}]}
r_pf, keys_pf = rt_pd.pick(body, role="prefill")
assert r_pf is rt_pd.reps[0] and keys_pf
rt_pd.done(r_pf)
r_dec, keys_dec = rt_pd.pick(body)
assert r_dec is rt_pd.reps[1] and keys_dec
rt_pd.done(r_dec)
hk = keys_pf[0]
assert hk in rt_pd.reps[0].homes, "decode pick evicted prefill home"
assert hk in rt_pd.reps[1].homes, "decode home missing"

# Role flip across prefill boundary clears homes; decode <-> mixed keeps homes.
assert rt_pd.set_role("http://127.0.0.1:9302", "mixed")
assert hk in rt_pd.reps[1].homes, "decode->mixed unexpectedly cleared homes"
assert rt_pd.set_role("http://127.0.0.1:9301", "decode")
assert rt_pd.reps[0].homes == {}, f"prefill->decode did not clear homes: {rt_pd.reps[0].homes}"
rt_pd.reps[0].remember_home(hk, clock_t[0])
code, _ = rt_pd.apply_roles({"http://127.0.0.1:9301": "prefill", "http://127.0.0.1:9302": "decode"})
assert code == 200
assert rt_pd.reps[0].homes == {}, f"apply_roles decode->prefill did not clear homes: {rt_pd.reps[0].homes}"
assert hk in rt_pd.reps[1].homes, "apply_roles kept decode home should persist"
print("OK")
"""
        p = subprocess.run(
            [sys.executable, "-I", "-B", "-W", "error", "-c", script, rt_dir],
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p.returncode, 0, f"stdout={p.stdout}\nstderr={p.stderr}")
        self.assertEqual(p.stdout.strip(), "OK")

    def test_gmu_overflow_int_rejected_as_value_error(self) -> None:
        """Manifest integer > float range (10**400) raises ValueError, never uncaught OverflowError."""
        huge = 10**400
        with self.assertRaises(ValueError):
            repro._validate_gpu_memory_utilization(huge, allow_none=True)
        with self.assertRaises(ValueError):
            repro._validate_gpu_memory_utilization(huge, allow_none=False)
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "overflow_manifest.json"
            base_raw = json.loads((REPRO_DIR / "best_build.json").read_text(encoding="utf-8"))
            base_raw["builds"]["v1-current"]["gpu_memory_utilization"] = huge
            mpath.write_text(json.dumps(base_raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                repro.load_and_validate_build(mpath, "v1-current")
            p = _run_repro(["--manifest", str(mpath), "--build", "v1-current", "--dry-run", "--mock-8xh100"])
            self.assertEqual(p.returncode, 2, p.stderr)
            self.assertIn("ValueError", p.stderr)
            self.assertNotIn("OverflowError", p.stderr)

    def test_sigterm_boot_verify_and_double_sigterm_teardown(self) -> None:
        """SIGTERM during boot/verify tears down cleanly (rc=143); 2nd SIGTERM during teardown is ignored; keep-running exits 0."""
        def _free_block() -> tuple[int, int]:
            blocks = list(range(20000, 58000, 20))
            start = _SYS_RNG.randrange(len(blocks))
            for i in range(len(blocks)):
                base = blocks[(start + i) % len(blocks)]
                socks = []
                ok = True
                for port in (base, *(base + 1 + j for j in range(8))):
                    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    try:
                        s.bind(("127.0.0.1", port))
                        socks.append(s)
                    except OSError:
                        s.close()
                        ok = False
                        break
                for s in socks:
                    s.close()
                if ok:
                    return base, base + 1
            raise RuntimeError("no free port block found")

        def _pid_alive(pid: int) -> bool:
            try:
                os.kill(pid, 0)
                return True
            except ProcessLookupError:
                return False

        # (a) SIGTERM during run_verification in run_mock_clean_box -> rc=143, router dead, fleet_state cleared.
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td) / "wd_verify_sig"
            rport, bport = _free_block()
            marker = Path(td) / "in_verify"
            harness = r"""
import pathlib, sys, time
sys.path.insert(0, sys.argv[1])
import repro
wd = pathlib.Path(sys.argv[2])
rport, bport = int(sys.argv[3]), int(sys.argv[4])
marker = pathlib.Path(sys.argv[5])
vend = repro.verify_vendored_runtime()
_, spec = repro.load_and_validate_build(repro.DEFAULT_MANIFEST, "v1-current")
spec["router"]["port"] = rport
spec["router"]["base_port"] = bport
def _slow_verify(*_a, **_kw):
    marker.write_text("ready", encoding="utf-8")
    time.sleep(30.0)
    return {"ok": True}
repro.run_verification = _slow_verify
repro.run_mock_clean_box("v1-current", spec, vendored_sha=vend, workdir=wd, keep_running=False)
"""
            proc = subprocess.Popen(
                [sys.executable, "-I", "-B", "-W", "error", "-c", harness, str(REPRO_DIR), str(wd), str(rport), str(bport), str(marker)],
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1"},
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                deadline = time.monotonic() + 20.0
                while not marker.exists():
                    if proc.poll() is not None:
                        out, err = proc.communicate(timeout=5.0)
                        self.fail(f"harness exited early rc={proc.returncode}: stdout={out} stderr={err}")
                    self.assertLess(time.monotonic(), deadline, "timed out waiting for verification entry")
                    time.sleep(0.05)
                state_path = wd / "fleet_state.json"
                self.assertTrue(state_path.exists())
                router_pid = int(json.loads(state_path.read_text(encoding="utf-8"))["router_pid"])
                self.assertTrue(_pid_alive(router_pid))
                proc.send_signal(signal.SIGTERM)
                out, err = proc.communicate(timeout=15.0)
                self.assertEqual(proc.returncode, 143, f"expected 143, got {proc.returncode}: out={out} err={err}")
                self.assertFalse(_pid_alive(router_pid), f"orphaned router pid {router_pid}")
                self.assertFalse(state_path.exists(), "fleet_state.json not cleared on SIGTERM")
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    s.bind(("127.0.0.1", rport))
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5.0)

        # (b) Double-SIGTERM during teardown (stubborn router takes 0.7s to exit on SIGTERM) -> SIG_IGN protects finally:.
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td) / "wd_double_sig"
            rport, bport = _free_block()
            marker = Path(td) / "in_wait"
            teardown_marker = Path(td) / "router_got_term"
            harness2 = r"""
import pathlib, sys, time
sys.path.insert(0, sys.argv[1])
import repro
wd = pathlib.Path(sys.argv[2])
rport, bport = int(sys.argv[3]), int(sys.argv[4])
marker = pathlib.Path(sys.argv[5])
td_marker = pathlib.Path(sys.argv[6])
vend = repro.verify_vendored_runtime()
_, spec = repro.load_and_validate_build(repro.DEFAULT_MANIFEST, "v1-current")
spec["router"]["port"] = rport
spec["router"]["base_port"] = bport
stubborn_code = chr(10).join([
    "import pathlib, signal, sys, time",
    "def _h(_s, _f):",
    "    pathlib.Path(sys.argv[1]).write_text('term', encoding='utf-8')",
    "    time.sleep(0.7)",
    "    raise SystemExit(0)",
    "signal.signal(signal.SIGTERM, _h)",
    "pathlib.Path(sys.argv[2]).touch()",
    "while True: time.sleep(1.0)",
])
repro.build_router_cmd = lambda *_a, **_kw: [sys.executable, "-I", "-B", "-c", stubborn_code, str(td_marker), str(marker) + ".armed"]
def _block_ready(*_a, **_kw):
    marker.write_text("ready", encoding="utf-8")
    time.sleep(30.0)
    return 0.0
repro.wait_ready = _block_ready
repro.run_mock_clean_box("v1-current", spec, vendored_sha=vend, workdir=wd, keep_running=False)
"""
            proc2 = subprocess.Popen(
                [sys.executable, "-I", "-B", "-W", "error", "-c", harness2, str(REPRO_DIR), str(wd), str(rport), str(bport), str(marker), str(teardown_marker)],
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1"},
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                deadline = time.monotonic() + 20.0
                while not (marker.exists() and Path(str(marker) + ".armed").exists()):
                    if proc2.poll() is not None:
                        out, err = proc2.communicate(timeout=5.0)
                        self.fail(f"harness2 exited early rc={proc2.returncode}: stdout={out} stderr={err}")
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.05)
                state_path = wd / "fleet_state.json"
                router_pid = int(json.loads(state_path.read_text(encoding="utf-8"))["router_pid"])
                proc2.send_signal(signal.SIGTERM)
                td_deadline = time.monotonic() + 5.0
                while not teardown_marker.exists() and time.monotonic() < td_deadline:
                    time.sleep(0.02)
                self.assertTrue(teardown_marker.exists(), "stubborn router did not receive first SIGTERM")
                proc2.send_signal(signal.SIGTERM)
                out, err = proc2.communicate(timeout=15.0)
                self.assertEqual(proc2.returncode, 143, f"expected 143 after double SIGTERM, got {proc2.returncode}: err={err}")
                self.assertFalse(_pid_alive(router_pid), f"orphaned stubborn router pid {router_pid}")
                self.assertFalse(state_path.exists(), "fleet_state.json leaked after double SIGTERM")
            finally:
                if proc2.poll() is None:
                    proc2.kill()
                    proc2.wait(timeout=5.0)

        # (c) SIGTERM during run_live boot -> rc=143 + docker rm -f + SIG_IGN teardown + fleet_state cleared.
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td) / "wd_live_sig"
            rport, bport = _free_block()
            marker = Path(td) / "live_in_boot"
            rm_log = Path(td) / "docker_rm.json"
            weights_d = Path(td) / "weights"
            weights_d.mkdir()
            harness_live = r"""
import json, pathlib, subprocess, sys, time
sys.path.insert(0, sys.argv[1])
import repro
wd = pathlib.Path(sys.argv[2])
rport, bport = int(sys.argv[3]), int(sys.argv[4])
marker = pathlib.Path(sys.argv[5])
rm_log = pathlib.Path(sys.argv[6])
weights_d = pathlib.Path(sys.argv[7])
vend = repro.verify_vendored_runtime()
_, spec = repro.load_and_validate_build(repro.DEFAULT_MANIFEST, "v1-rollback")
spec["copies"] = 1
spec["layout"] = "1x1"
spec["router"]["port"] = rport
spec["router"]["base_port"] = bport
_orig_disc = repro.pin_plan.discover_topology
repro.pin_plan.discover_topology = lambda *_a, **_kw: _orig_disc(mock_8xh100=True)
repro.preflight_live = lambda *_a, **_kw: {"ok": True}
repro.stage_weights = lambda *_a, **_kw: (weights_d, None)
repro.ensure_docker_image = lambda *_a, **_kw: None
repro.build_engine_container_cmd = lambda *_a, **_kw: [sys.executable, "-I", "-B", "-c", "import time; time.sleep(30)"]
removed = []
orig_run = subprocess.run
def _fake_run(cmd, *a, **kw):
    if isinstance(cmd, list) and cmd[:3] == ["docker", "rm", "-f"]:
        removed.append(cmd[3])
        rm_log.write_text(json.dumps(removed), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    return orig_run(cmd, *a, **kw)
subprocess.run = _fake_run
def _block_wait_rep(*_a, **_kw):
    marker.write_text("ready", encoding="utf-8")
    time.sleep(30.0)
repro.wait_replicas_ready = _block_wait_rep
repro.run_live(
    "v1-rollback",
    spec,
    vendored_sha=vend,
    source="local",
    workdir=wd,
    weights_dir=weights_d,
    drafter_dir=None,
    weights_url=None,
    drafter_url=None,
    specpilot_tree=None,
    specpilot_venv=None,
    gpus_spec="0",
    use_pin=False,
    keep_running=False,
    replace_running=False,
    skip_verify=True,
    allow_greedy_only=False,
)
"""
            proc_live = subprocess.Popen(
                [
                    sys.executable, "-I", "-B", "-W", "error", "-c", harness_live,
                    str(REPRO_DIR), str(wd), str(rport), str(bport), str(marker), str(rm_log), str(weights_d),
                ],
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1"},
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                deadline = time.monotonic() + 20.0
                while not marker.exists():
                    if proc_live.poll() is not None:
                        out, err = proc_live.communicate(timeout=5.0)
                        self.fail(f"harness_live exited early rc={proc_live.returncode}: out={out} err={err}")
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.05)
                proc_live.send_signal(signal.SIGTERM)
                out, err = proc_live.communicate(timeout=15.0)
                self.assertEqual(proc_live.returncode, 143, f"expected 143, got {proc_live.returncode}: out={out} err={err}")
                self.assertTrue(rm_log.exists(), "docker rm -f was not invoked on SIGTERM during run_live boot")
                self.assertEqual(len(json.loads(rm_log.read_text(encoding="utf-8"))), 1)
                self.assertFalse((wd / "fleet_state.json").exists(), "fleet_state.json leaked in run_live")
            finally:
                if proc_live.poll() is None:
                    proc_live.kill()
                    proc_live.wait(timeout=5.0)

        # (d) --mock-clean-box --keep-running SIGTERM while idle serving -> clean rc=0 + fleet_state cleared.
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td) / "wd_keep_running"
            rport, bport = _free_block()
            mpath = Path(td) / "keep_manifest.json"
            raw = json.loads((REPRO_DIR / "best_build.json").read_text(encoding="utf-8"))
            raw["builds"]["v1-current"]["router"]["port"] = rport
            raw["builds"]["v1-current"]["router"]["base_port"] = bport
            mpath.write_text(json.dumps(raw), encoding="utf-8")
            proc_kr = subprocess.Popen(
                [
                    sys.executable, "-I", "-B", "-W", "error", str(REPRO_DIR / "repro.py"),
                    "--manifest", str(mpath), "--build", "v1-current",
                    "--workdir", str(wd), "--mock-clean-box", "--keep-running",
                ],
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1"},
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                assert proc_kr.stdout is not None
                ready_line = proc_kr.stdout.readline()
                self.assertIn('"ready": true', ready_line, f"unexpected stdout: {ready_line}")
                state_path = wd / "fleet_state.json"
                router_pid = int(json.loads(state_path.read_text(encoding="utf-8"))["router_pid"])
                proc_kr.send_signal(signal.SIGTERM)
                out, err = proc_kr.communicate(timeout=15.0)
                self.assertEqual(proc_kr.returncode, 0, f"expected 0 on idle SIGTERM, got {proc_kr.returncode}: err={err}")
                self.assertFalse(_pid_alive(router_pid))
                self.assertFalse(state_path.exists())
            finally:
                if proc_kr.poll() is None:
                    proc_kr.kill()
                    proc_kr.wait(timeout=5.0)

    def test_router_lock_and_policy_switch_prefill_accounting(self) -> None:
        """#626 stats() callback outside lock + #631 pick_with_work/handler open_prefill policy-switch safety."""
        rt_dir = str(REPRO_DIR / "runtime")
        script = r"""
import http.client, http.server, json, socketserver, sys, threading
sys.path.insert(0, sys.argv[1])
import router

# 1. #626: stats() calls extra() outside rt.lock (non-blocking acquire inside extra() succeeds).
rt_s = router.Router(["http://127.0.0.1:9401"], policy="round-robin")
rt_s.reps[0].ready = True
rt_s.polled = True
lock_free = []
def _extra():
    got = rt_s.lock.acquire(blocking=False)
    if got:
        rt_s.lock.release()
    lock_free.append(got)
    return {"lock_free": got}
rt_s.extra = _extra
st = rt_s.stats()
assert st["ready"] is True, st
assert lock_free == [True] and st["autoscale"]["lock_free"] is True, (lock_free, st)

# 2. #631: pick_with_work() recomputes keys/work under lock when policy flips round-robin -> prefix-work.
class _FlipOnSecondEnter:
    def __init__(self, target):
        self._lock = threading.Lock()
        self._target = target
        self._enters = 0
    def __enter__(self):
        self._lock.acquire()
        self._enters += 1
        if self._enters == 2:
            self._target.policy = "prefix-work"
        return self
    def __exit__(self, *a):
        self._lock.release()

rt_sw = router.Router(["http://127.0.0.1:9402"], policy="round-robin", block=16)
rt_sw.reps[0].ready = True
rt_sw.lock = _FlipOnSecondEnter(rt_sw)
body = {"messages": [{"role": "user", "content": "A" * 64}]}
expected_pchars = len(router.prompt_text(body))
assert expected_pchars >= 64, expected_pchars
r, keys, _, pf_work = rt_sw.pick_with_work(body)
assert r is rt_sw.reps[0], r
assert len(keys) >= 1, keys
assert pf_work == expected_pchars, f"expected pf_work={expected_pchars} after policy flip, got {pf_work}"
assert r.open_prefill == expected_pchars, f"expected open_prefill={expected_pchars}, got {r.open_prefill}"
rt_sw.prefill_done(r, pf_work)
rt_sw.done(r)
assert r.open_prefill == 0 and r.open == 0
# The stock pool must also recompute keys if policy changes between lock acquisitions.
rt_stock = router.Router(["http://127.0.0.1:9403"], policy="round-robin", block=16)
rt_stock.stock_reps = [rt_stock.reps.pop()]
rt_stock.stock_reps[0].ready = True
rt_stock.lock = _FlipOnSecondEnter(rt_stock)
r, keys, _, work = rt_stock.pick_stock(body)
assert r is rt_stock.stock_reps[0] and keys, keys
assert work == expected_pchars == r.open_prefill, (work, r.open_prefill)
rt_stock.prefill_done(r, work)
rt_stock.done(r)
assert r.open_prefill == 0 and r.open == 0

# 3. #631: make_handler releases open_prefill even if policy flips prefix-work -> round-robin right after pick.
class _Backend(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_a):
        pass
    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n:
            self.rfile.read(n)
        resp = json.dumps({
            "id": "cmpl-1",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)

class _Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    # One request per server. Reading the HTTP body can precede Router.done().
    def finish_request(self, request, client_address):
        super().finish_request(request, client_address)
        if hasattr(self, "finished"):
            self.finished.set()

def _post_chat(server, payload: bytes) -> int:
    server.finished = threading.Event()
    port = server.server_address[1]
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        c.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
        resp = c.getresponse()
        resp.read()
    finally:
        c.close()
    assert server.finished.wait(2), "router request did not finish"
    return resp.status

be = _Srv(("127.0.0.1", 0), _Backend)
be_url = f"http://127.0.0.1:{be.server_address[1]}"
be_t = threading.Thread(target=be.serve_forever, daemon=True)
be_t.start()
try:
    rt_h = router.Router([be_url], policy="prefix-work", block=16)
    rt_h.reps[0].ready = True
    rt_h.polled = True
    _orig_pww = router.Router.pick_with_work
    def _flip_after_pick(b, exclude=(), role=None):
        res = _orig_pww(rt_h, b, exclude=exclude, role=role)
        rt_h.policy = "round-robin"
        return res
    rt_h.pick_with_work = _flip_after_pick
    rsrv = _Srv(("127.0.0.1", 0), router.make_handler(rt_h))
    rt_t = threading.Thread(target=rsrv.serve_forever, daemon=True)
    rt_t.start()
    try:
        st_code = _post_chat(rsrv, json.dumps(body).encode("utf-8"))
        assert st_code == 200, st_code
        assert rt_h.reps[0].open_prefill == 0, f"leaked open_prefill={rt_h.reps[0].open_prefill}"
        assert rt_h.reps[0].open == 0, f"leaked open={rt_h.reps[0].open}"
    finally:
        rsrv.shutdown()
        rsrv.server_close()

    # 4. #631: P/D prefill leg uses pick_with_work and releases open_prefill even on policy flip round-robin -> prefix-work.
    be_pf = _Srv(("127.0.0.1", 0), _Backend)
    pf_url = f"http://127.0.0.1:{be_pf.server_address[1]}"
    pf_t = threading.Thread(target=be_pf.serve_forever, daemon=True)
    pf_t.start()
    try:
        rt_pd = router.Router([pf_url, be_url], policy="round-robin", block=16)
        rt_pd.reps[0].role = "prefill"
        rt_pd.reps[0].ready = True
        rt_pd.reps[1].role = "decode"
        rt_pd.reps[1].ready = True
        rt_pd.polled = True
        _orig_pww_pd = router.Router.pick_with_work
        flipped = [False]
        def _flip_pd_prefill(b, exclude=(), role=None):
            if role == "prefill" and not flipped[0]:
                flipped[0] = True
                rt_pd.policy = "prefix-work"
            return _orig_pww_pd(rt_pd, b, exclude=exclude, role=role)
        rt_pd.pick_with_work = _flip_pd_prefill
        psrv = _Srv(("127.0.0.1", 0), router.make_handler(rt_pd))
        ps_t = threading.Thread(target=psrv.serve_forever, daemon=True)
        ps_t.start()
        try:
            st_code = _post_chat(psrv, json.dumps(body).encode("utf-8"))
            assert st_code == 200, st_code
            assert flipped[0], "P/D prefill did not call pick_with_work"
            assert rt_pd.reps[0].open_prefill == 0, f"P/D leaked prefill open_prefill={rt_pd.reps[0].open_prefill}"
            assert rt_pd.reps[0].open == 0 and rt_pd.reps[1].open == 0
        finally:
            psrv.shutdown()
            psrv.server_close()
    finally:
        be_pf.shutdown()
        be_pf.server_close()
finally:
    be.shutdown()
    be.server_close()
print("OK")
"""
        p = subprocess.run(
            [sys.executable, "-I", "-B", "-W", "error", "-c", script, rt_dir],
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p.returncode, 0, f"stdout={p.stdout}\nstderr={p.stderr}")

    def test_router_probe_drain_lock_safety(self) -> None:
        """Vendored router probe, stall_check, streaming, and main shutdown hold rt.lock safely."""
        rt_dir = str(REPRO_DIR / "runtime")
        script = r"""
import http.client
import http.server
import io
import json
import os
import signal
import socket
import socketserver
import sys
import threading
import time

sys.path.insert(0, sys.argv[1])
import router


class _TrackLock:
    def __init__(self):
        self._lock = threading.RLock()
        self.depth = 0

    @property
    def held(self) -> bool:
        return self.depth > 0

    def __enter__(self):
        self._lock.acquire()
        self.depth += 1
        return self

    def __exit__(self, *a):
        self.depth -= 1
        self._lock.release()


class _LockedList(list):
    def __init__(self, items, lock):
        super().__init__(items)
        self._lock = lock
        self._enforce = False

    def __iter__(self):
        if self._enforce:
            assert self._lock.held, "iterated replica list without rt.lock"
        return super().__iter__()

    def __contains__(self, item):
        if self._enforce:
            assert self._lock.held, "checked membership in replica list without rt.lock"
        return super().__contains__(item)


class _StrictReplica(router.Replica):
    _LOCKED_WRITES = frozenset({"bad_polls", "not_ready_polls", "mode", "load", "progress_t"})

    def __init__(self, url, lock):
        object.__setattr__(self, "_track_lock", lock)
        object.__setattr__(self, "_enforce_writes", False)
        object.__setattr__(self, "_enforce_mode_read", False)
        object.__setattr__(self, "_enforce_ready_read", False)
        super().__init__(url, 8)

    def __setattr__(self, name, value):
        if name in self._LOCKED_WRITES and object.__getattribute__(self, "_enforce_writes"):
            assert object.__getattribute__(self, "_track_lock").held, f"wrote r.{name} without rt.lock"
        object.__setattr__(self, name, value)

    def __getattribute__(self, name):
        if name == "mode" and object.__getattribute__(self, "_enforce_mode_read"):
            assert object.__getattribute__(self, "_track_lock").held, "read r.mode without rt.lock"
        if name == "ready" and object.__getattribute__(self, "_enforce_ready_read"):
            assert object.__getattribute__(self, "_track_lock").held, "read r.ready without rt.lock"
        return object.__getattribute__(self, name)


# 1. Router.resolve() DNS OSError fallback reads self.reps under self.lock.
rt_dns = router.Router(["http://127.0.0.1:9501"], policy="prefix")
lk_dns = _TrackLock()
rt_dns.lock = lk_dns
rt_dns.reps = _LockedList(rt_dns.reps, lk_dns)
rt_dns.reps._enforce = True
rt_dns.dns = ("example.invalid", 9501)
_orig_gai = socket.getaddrinfo
def _fail_gai(*a, **kw):
    raise OSError("dns hiccup")
socket.getaddrinfo = _fail_gai
try:
    urls = rt_dns.resolve()
    assert urls == ["http://127.0.0.1:9501"], urls
finally:
    socket.getaddrinfo = _orig_gai


# 2. Router.check() lock discipline: stock_reps check, bad_polls/not_ready_polls/mode/load writes,
#    say() outside lock (both ready & down), on_ready outside lock, is_ready snapshot (no unlocked r.ready read).
class _FakeConn:
    def close(self):
        pass

class _FakeResp:
    def __init__(self, status: int, body: bytes = b""):
        self.status = status
        self._body = body

    def read(self):
        return self._body

rt_chk = router.Router(["http://127.0.0.1:9502"], policy="prefix")
lk_chk = _TrackLock()
rt_chk.lock = lk_chk
rep = _StrictReplica("http://127.0.0.1:9502", lk_chk)
rep.static_mode = "fallback-mode"
rt_chk.reps = _LockedList([rep], lk_chk)
rt_chk.stock_reps = _LockedList([], lk_chk)
rt_chk.reps._enforce = True
rt_chk.stock_reps._enforce = True
object.__setattr__(rep, "_enforce_writes", True)
object.__setattr__(rep, "_enforce_ready_read", True)

say_events = []
cb_events = []
_orig_say = router.say
_orig_open_url = router.open_url
def _spy_say(msg):
    assert not lk_chk.held, f"say() called while rt.lock held: {msg}"
    say_events.append(msg)
router.say = _spy_say
rt_chk.on_ready = lambda: cb_events.append(lk_chk.held)

try:
    # 2a. Ready transition + /info 200 + /metrics 200
    def _open_ready_ok(url, **kw):
        assert not lk_chk.held, f"open_url({url}) called while rt.lock held"
        if url.endswith("/ready"):
            return _FakeConn(), _FakeResp(200, b"ok")
        if url.endswith("/info"):
            return _FakeConn(), _FakeResp(200, b'{"mode":"v1-mode"}')
        if url.endswith("/metrics"):
            return _FakeConn(), _FakeResp(200, b"vllm:num_requests_running 2\nvllm:num_requests_waiting 1\n")
        raise AssertionError(url)
    router.open_url = _open_ready_ok
    rt_chk.check(rep)
    with lk_chk:
        assert rep.ready is True and rep.mode == "v1-mode" and rep.bad_polls == 0
        assert rep.load is not None
    assert cb_events == [False], cb_events
    assert any("ready" in m for m in say_events), say_events

    # 2b. Metrics fetch OSError clears r.load under lock
    def _open_metrics_err(url, **kw):
        if url.endswith("/ready"):
            return _FakeConn(), _FakeResp(200, b"ok")
        if url.endswith("/metrics"):
            raise OSError("metrics down")
        raise AssertionError(url)
    router.open_url = _open_metrics_err
    rt_chk.check(rep)
    with lk_chk:
        assert rep.load is None

    # 2c. Single poll timeout increments bad_polls & not_ready_polls under lock (stays ready on 1st)
    def _open_timeout(url, **kw):
        raise OSError("timed out")
    router.open_url = _open_timeout
    rt_chk.check(rep)
    with lk_chk:
        assert rep.ready is True and rep.bad_polls == 1 and rep.not_ready_polls == 1

    # 2d. Second poll timeout takes replica down, logs outside lock, clears r.load under lock
    say_events.clear()
    rt_chk.check(rep)
    with lk_chk:
        assert rep.ready is False and rep.bad_polls == 2 and rep.not_ready_polls == 2 and rep.load is None
    assert any("down" in m for m in say_events), say_events

    # 2e. Stock replica turning ready does NOT invoke on_ready callback
    cb_events.clear()
    srep = _StrictReplica("http://127.0.0.1:9503", lk_chk)
    with lk_chk:
        rt_chk.stock_reps.append(srep)
    object.__setattr__(srep, "_enforce_writes", True)
    object.__setattr__(srep, "_enforce_ready_read", True)
    router.open_url = _open_ready_ok
    rt_chk.check(srep)
    assert cb_events == [], f"stock replica unexpectedly fired on_ready: {cb_events}"
finally:
    router.say = _orig_say
    router.open_url = _orig_open_url


# 3. Router.stall_check() snapshots reps + stock_reps under self.lock.
rt_st = router.Router(["http://127.0.0.1:9504"], policy="prefix")
lk_st = _TrackLock()
rt_st.lock = lk_st
rt_st.stall_s = 10.0
rt_st.reps = _LockedList(rt_st.reps, lk_st)
rt_st.stock_reps = _LockedList([router.Replica("http://127.0.0.1:9505", 8)], lk_st)
rt_st.reps._enforce = True
rt_st.stock_reps._enforce = True
rt_st.stall_check()


# 4. Relay._stream() reads r.mode and writes r.progress_t under rt.lock.
class _StreamBackend(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n:
            self.rfile.read(n)
        payload = (
            b'data: {"id":"cmpl-1","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\n'
            b'data: [DONE]\n\n'
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *a):
        pass

class _Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

be = _Srv(("127.0.0.1", 0), _StreamBackend)
be_url = f"http://127.0.0.1:{be.server_address[1]}"
threading.Thread(target=be.serve_forever, daemon=True).start()
try:
    rt_s = router.Router([be_url], policy="prefix")
    lk_s = _TrackLock()
    rt_s.lock = lk_s
    s_rep = _StrictReplica(be_url, lk_s)
    s_rep.ready = True
    s_rep.mode = "stream-mode"
    rt_s.reps = [s_rep]
    rt_s.polled = True
    object.__setattr__(s_rep, "_enforce_writes", True)
    object.__setattr__(s_rep, "_enforce_mode_read", True)
    rsrv = _Srv(("127.0.0.1", 0), router.make_handler(rt_s))
    threading.Thread(target=rsrv.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", rsrv.server_address[1], timeout=5)
        try:
            body = json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode()
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read()
            assert resp.status == 200, resp.status
            assert resp.getheader("X-Serve-Mode") == "stream-mode", resp.getheader("X-Serve-Mode")
            assert b"[DONE]" in raw, raw
            with lk_s:
                assert s_rep.progress_t > 0.0
        finally:
            conn.close()
    finally:
        rsrv.shutdown()
        rsrv.server_close()
finally:
    be.shutdown()
    be.server_close()


# 5. router.main() reads rt.open under rt.lock during drain + exit, and calls srv.server_close() after shutdown().
def _run_main_case(open_value: int, expected_rc: int):
    events = []
    lk_m = _TrackLock()

    class _FakeRouter(router.Router):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.lock = lk_m
            self._enforce_open = False
            self._open_val = open_value

        @property
        def open(self) -> int:
            if self._enforce_open:
                assert lk_m.held, "router.main read rt.open without rt.lock"
            return self._open_val

        @open.setter
        def open(self, v: int) -> None:
            self._open_val = v

        def poll(self, stop_ev):
            stop_ev.wait(0.05)

        def wake_poll(self):
            self._enforce_open = True
            super().wake_poll()

    class _FakeTCPServer:
        allow_reuse_address = True
        daemon_threads = True
        request_queue_size = 128

        def __init__(self, addr, handler):
            self.addr = addr

        def serve_forever(self):
            pass

        def shutdown(self):
            events.append("shutdown")

        def server_close(self):
            events.append("server_close")

    _o_router = router.Router
    _o_tcp = socketserver.ThreadingTCPServer
    _o_sig = signal.signal
    _o_say = router.say
    _o_sleep = time.sleep
    _o_drain = os.environ.get("SERVE_DRAIN_S")
    handlers = {}
    def _fake_sig(sig, fn):
        handlers[sig] = fn
        if sig == signal.SIGINT:
            fn(signal.SIGTERM, None)

    router.Router = _FakeRouter
    socketserver.ThreadingTCPServer = _FakeTCPServer
    signal.signal = _fake_sig
    router.say = lambda msg: events.append(("say", msg))
    def _fake_sleep(s):
        events.append("sleep")
        _o_sleep(0.005)
    time.sleep = _fake_sleep
    os.environ["SERVE_DRAIN_S"] = "0.01"
    try:
        rc = router.main(["--port", "0", "--replicas", "http://127.0.0.1:9506"])
    finally:
        router.Router = _o_router
        socketserver.ThreadingTCPServer = _o_tcp
        signal.signal = _o_sig
        router.say = _o_say
        time.sleep = _o_sleep
        if _o_drain is None:
            os.environ.pop("SERVE_DRAIN_S", None)
        else:
            os.environ["SERVE_DRAIN_S"] = _o_drain

    assert rc == expected_rc, f"expected rc={expected_rc}, got {rc}"
    assert "shutdown" in events and "server_close" in events, events
    assert events.index("shutdown") < events.index("server_close"), events

_run_main_case(0, 0)
_run_main_case(2, 7)
print("OK")
"""
        p = subprocess.run(
            [sys.executable, "-I", "-B", "-W", "error", "-c", script, rt_dir],
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p.returncode, 0, f"stdout={p.stdout}\nstderr={p.stderr}")

    def test_revendor_690e6b1c_and_env_keepalive_guards(self) -> None:
        """Verify 690e6b1c router 429 cap lock snapshots (all 4 paths), bool-weight rejection, and ENV-ONLY keep-alive."""
        # 1. Vendored router.py snapshots cap_max_open & all 3 cap_per_rep 429 paths under rt.lock + rejects bool weights.
        rt_dir = str((REPRO_DIR / "runtime").resolve())
        script = r"""
import http.client, json, socket, socketserver, sys, threading
sys.path.insert(0, sys.argv[1])
import router

class _MutatingLock:
    def __init__(self, on_exit):
        self._lock = threading.RLock()
        self._on_exit = on_exit
    def __enter__(self):
        self._lock.acquire()
        return self
    def __exit__(self, exc_type, exc, tb):
        try:
            self._on_exit()
        finally:
            self._lock.release()
        return False

def _closed_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port

def _run_429_case(kind):
    orig_sleep = router.time.sleep
    sleep_calls = 0
    if kind == "per_rep_refused":
        dead_port = _closed_port()
        urls = [f"http://127.0.0.1:{dead_port}", "http://127.0.0.1:19992"]
    else:
        urls = ["http://127.0.0.1:19991"]

    rt = router.Router(
        urls,
        policy="round-robin",
        max_open=1 if kind == "global" else 0,
        max_open_per_replica=1 if kind != "global" else 0,
        wait_ready_s=5.0 if kind == "per_rep_wait" else 0.0,
    )
    if kind == "global":
        rt.reps[0].ready = True
        rt.open = 1
        def _flip():
            if rt.rejected_429 > 0:
                rt.max_open = 999
    elif kind == "per_rep_initial":
        rt.reps[0].ready = True
        rt.reps[0].open = 1
        def _flip():
            if rt.rejected_429 > 0:
                rt.max_open_per_replica = 777
    elif kind == "per_rep_wait":
        rt.reps[0].ready = False
        rt.reps[0].open = 1
        def _fake_sleep(_sec):
            nonlocal sleep_calls
            sleep_calls += 1
            rt.reps[0].ready = True
        router.time.sleep = _fake_sleep
        def _flip():
            if rt.rejected_429 > 0:
                rt.max_open_per_replica = 777
    elif kind == "per_rep_refused":
        rt.reps[0].ready = True
        rt.reps[0].open = 0
        rt.reps[1].ready = True
        rt.reps[1].open = 1
        def _flip():
            if rt.rejected_429 > 0:
                rt.max_open_per_replica = 777
    else:
        raise ValueError(kind)

    rt.lock = _MutatingLock(_flip)
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), router.make_handler(rt))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        payload = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        conn.close()
        assert resp.status == 429, (kind, resp.status, body)
        msg = body["error"]["message"]
        if kind == "global":
            assert "(1 open requests)" in msg, f"{kind} 429 leaked post-lock value: {msg!r}"
            assert "999" not in msg, f"{kind} 429 used unlocked read: {msg!r}"
        else:
            assert "(1 open/server)" in msg, f"{kind} 429 leaked post-lock value: {msg!r}"
            assert "777" not in msg, f"{kind} 429 used unlocked read: {msg!r}"
            assert rt.rejected_429_per_replica == 1, (kind, rt.rejected_429_per_replica)
        if kind == "per_rep_wait":
            assert sleep_calls >= 1, f"per_rep_wait did not enter wait loop: sleep_calls={sleep_calls}"
            deadline = router.time.monotonic() + 2.0
            while rt.pending != 0 and router.time.monotonic() < deadline:
                orig_sleep(0.01)
            assert rt.pending == 0, f"per_rep_wait leaked pending={rt.pending}"
        elif kind == "per_rep_refused":
            assert rt.reps[0].ready is False, "per_rep_refused did not hit refused->down->r2 path"
    finally:
        router.time.sleep = orig_sleep
        srv.shutdown()
        srv.server_close()

for _kind in ("global", "per_rep_initial", "per_rep_wait", "per_rep_refused"):
    _run_429_case(_kind)

# Bool weight rejection (690e6b1c)
rt_w = router.Router(["http://127.0.0.1:19991"], policy="round-robin")
for bad_w in (True, False):
    try:
        rt_w.set_weight("http://127.0.0.1:19991", bad_w)
    except ValueError as exc:
        assert "bool" in str(exc).lower(), str(exc)
    else:
        raise AssertionError(f"set_weight({bad_w!r}) must raise ValueError")
for ok_w in (0, 0.0, 0.5, 1, 1.0):
    assert rt_w.set_weight("http://127.0.0.1:19991", ok_w) is True
print("OK")
"""
        p = subprocess.run(
            [sys.executable, "-I", "-B", "-W", "error", "-c", script, rt_dir],
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p.returncode, 0, f"stdout={p.stdout}\nstderr={p.stderr}")
        self.assertEqual(p.stdout.strip(), "OK")

        # 2. Every manifest build pins ENV-ONLY keep-alive=75 and never passes --timeout-keep-alive CLI flag.
        manifest = json.loads((REPRO_DIR / "best_build.json").read_text(encoding="utf-8"))
        for bname, bspec in manifest["builds"].items():
            eng = bspec["engine"]
            env_d = bspec.get("engine_env") or {}
            if eng == "vllm":
                self.assertEqual(env_d.get("VLLM_HTTP_TIMEOUT_KEEP_ALIVE"), "75", bname)
            else:
                self.assertEqual(env_d.get("SGLANG_TIMEOUT_KEEP_ALIVE"), "75", bname)
            for field in ("extra_engine_args", "speculative_extra_args"):
                for arg in (bspec.get(field) or []):
                    self.assertFalse(
                        str(arg).strip() == "--timeout-keep-alive"
                        or str(arg).strip().startswith("--timeout-keep-alive="),
                        f"{bname} {field} has forbidden CLI keep-alive flag: {arg!r}",
                    )

        # Dry-run verifies emitted docker_commands for default vLLM, SpecPilot, and hybrid stock-fallback vLLM replica.
        p_v = _run_repro(["--build", "v1-current", "--dry-run", "--mock-8xh100"])
        self.assertEqual(p_v.returncode, 0, p_v.stderr)
        v_cmd0 = json.loads(p_v.stdout)["docker_commands"][0]
        self.assertIn("VLLM_HTTP_TIMEOUT_KEEP_ALIVE=75", v_cmd0)
        self.assertFalse(any("--timeout-keep-alive" in a for a in v_cmd0))

        p_sp = _run_repro(
            ["--build", "v1-specpilot-dflash2", "--stock-fallback-replicas", "1", "--dry-run", "--mock-8xh100"]
        )
        self.assertEqual(p_sp.returncode, 0, p_sp.stderr)
        sp_cmds = json.loads(p_sp.stdout)["docker_commands"]
        self.assertIn("SGLANG_TIMEOUT_KEEP_ALIVE=75", sp_cmds[0])
        self.assertFalse(any("--timeout-keep-alive" in a for a in sp_cmds[0]))
        self.assertIn("VLLM_HTTP_TIMEOUT_KEEP_ALIVE=75", sp_cmds[-1])
        self.assertFalse(any("--timeout-keep-alive" in a for a in sp_cmds[-1]))

        # 3. Custom manifest omitting keep-alive env still receives default 75; explicit --env override works.
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "ka_manifest.json"
            raw = json.loads(json.dumps(manifest))
            raw["builds"]["v1-current"]["engine_env"] = {}
            raw["builds"]["v1-specpilot-dflash2"]["engine_env"].pop("SGLANG_TIMEOUT_KEEP_ALIVE", None)
            mpath.write_text(json.dumps(raw), encoding="utf-8")

            p_def_v = _run_repro(["--manifest", str(mpath), "--build", "v1-current", "--dry-run", "--mock-8xh100"])
            self.assertEqual(p_def_v.returncode, 0, p_def_v.stderr)
            self.assertIn("VLLM_HTTP_TIMEOUT_KEEP_ALIVE=75", json.loads(p_def_v.stdout)["docker_commands"][0])

            p_def_s = _run_repro(
                ["--manifest", str(mpath), "--build", "v1-specpilot-dflash2", "--dry-run", "--mock-8xh100"]
            )
            self.assertEqual(p_def_s.returncode, 0, p_def_s.stderr)
            self.assertIn("SGLANG_TIMEOUT_KEEP_ALIVE=75", json.loads(p_def_s.stdout)["docker_commands"][0])

            p_ov_v = _run_repro([
                "--manifest", str(mpath), "--build", "v1-current",
                "--env", "VLLM_HTTP_TIMEOUT_KEEP_ALIVE=120", "--dry-run", "--mock-8xh100",
            ])
            self.assertEqual(p_ov_v.returncode, 0, p_ov_v.stderr)
            ov_v_cmd = json.loads(p_ov_v.stdout)["docker_commands"][0]
            self.assertIn("VLLM_HTTP_TIMEOUT_KEEP_ALIVE=120", ov_v_cmd)
            self.assertNotIn("VLLM_HTTP_TIMEOUT_KEEP_ALIVE=75", ov_v_cmd)

            p_ov_s = _run_repro([
                "--manifest", str(mpath), "--build", "v1-specpilot-dflash2",
                "--env", "SGLANG_TIMEOUT_KEEP_ALIVE=90", "--dry-run", "--mock-8xh100",
            ])
            self.assertEqual(p_ov_s.returncode, 0, p_ov_s.stderr)
            ov_s_cmd = json.loads(p_ov_s.stdout)["docker_commands"][0]
            self.assertIn("SGLANG_TIMEOUT_KEEP_ALIVE=90", ov_s_cmd)
            self.assertNotIn("SGLANG_TIMEOUT_KEEP_ALIVE=75", ov_s_cmd)

        # 4. Invalid keep-alive env values are rejected fail-closed on both vLLM and SpecPilot.
        for bname, env_var in (
            ("v1-current", "VLLM_HTTP_TIMEOUT_KEEP_ALIVE"),
            ("v1-specpilot-dflash2", "SGLANG_TIMEOUT_KEEP_ALIVE"),
        ):
            for bad_val in ("", "   ", "0", "-5", "75.5", "75s", "nan", "inf"):
                p_bad = _run_repro([
                    "--build", bname, "--env", f"{env_var}={bad_val}", "--dry-run", "--mock-8xh100",
                ])
                self.assertEqual(p_bad.returncode, 2, f"{bname} {env_var}={bad_val!r} should fail: {p_bad.stderr}")
                self.assertIn(env_var, p_bad.stderr)

        # 5. Forbidden CLI --timeout-keep-alive is rejected in extra_engine_args and speculative_extra_args.
        with tempfile.TemporaryDirectory() as td:
            for idx, (bname, field, bad_args, hint_var) in enumerate([
                ("v1-current", "extra_engine_args", ["--timeout-keep-alive", "75"], "VLLM_HTTP_TIMEOUT_KEEP_ALIVE"),
                ("v1-current", "extra_engine_args", ["--timeout-keep-alive=75"], "VLLM_HTTP_TIMEOUT_KEEP_ALIVE"),
                ("v1-specpilot-dflash2", "extra_engine_args", ["--timeout-keep-alive", "75"], "SGLANG_TIMEOUT_KEEP_ALIVE"),
                ("v1-specpilot-dflash2", "speculative_extra_args", ["--timeout-keep-alive=75"], "SGLANG_TIMEOUT_KEEP_ALIVE"),
            ]):
                mpath = Path(td) / f"cli_ka_{idx}.json"
                raw = json.loads(json.dumps(manifest))
                raw["builds"][bname][field] = list(raw["builds"][bname].get(field) or []) + bad_args
                mpath.write_text(json.dumps(raw), encoding="utf-8")
                p_cli = _run_repro(["--manifest", str(mpath), "--build", bname, "--dry-run", "--mock-8xh100"])
                self.assertEqual(p_cli.returncode, 2, f"{bname} {field} {bad_args} should fail: {p_cli.stderr}")
                self.assertIn("--timeout-keep-alive", p_cli.stderr)
                self.assertIn(hint_var, p_cli.stderr)

    def test_709cf9e5_router_and_now15_parity(self) -> None:
        """Verify vendored router hardening, resume_cut default ON, home_ttl_s, and v1-specpilot-tp2-dflash2 parity."""
        from decimal import Decimal
        from fractions import Fraction
        import importlib.util
        import http.server
        import socket
        import socketserver
        import threading
        import time
        import urllib.error
        import urllib.request

        router_path = REPRO_DIR / "runtime" / "router.py"
        spec_mod = importlib.util.spec_from_file_location("vendored_router_parity_test", router_path)
        assert spec_mod is not None and spec_mod.loader is not None
        router_mod = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(router_mod)

        # 1. _req_int and _req_finite_float strict validation (including non-integral Decimal/Fraction).
        self.assertEqual(router_mod._req_int(1, "k", 1), 1)
        self.assertEqual(router_mod._req_int(32, "k", 1), 32)
        for bad_i in (
            True,
            False,
            0,
            -1,
            1.5,
            Decimal("1.5"),
            Fraction(3, 2),
            float("nan"),
            float("inf"),
            sys.maxsize + 1,
            "abc",
            None,
        ):
            with self.assertRaises(ValueError, msg=f"_req_int should reject {bad_i!r}"):
                router_mod._req_int(bad_i, "k", 1)

        self.assertEqual(router_mod._req_finite_float(0.0, "since", pos=False), 0.0)
        self.assertEqual(router_mod._req_finite_float(1.5, "max_s", pos=True), 1.5)
        for bad_f, pos in (
            (True, False),
            (False, False),
            (float("nan"), False),
            (float("inf"), False),
            (float("-inf"), False),
            ("nan", False),
            ("abc", False),
            (0.0, True),
            (-1.0, True),
        ):
            with self.assertRaises(ValueError, msg=f"_req_finite_float(pos={pos}) should reject {bad_f!r}"):
                router_mod._req_finite_float(bad_f, "x", pos=pos)

        # 2. capture_expire(now=0.0) must honor explicit 0.0 instead of falling back to time.time().
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ROUTER_RESUME_CUT", None)
            rt_exp = router_mod.Router(["http://127.0.0.1:9991"], policy="least-homes", balance=12)
        rt_exp.capture_set(True, k=2)
        rt_exp.capture_until = 10.0
        self.assertFalse(rt_exp.capture_expire(now=0.0))
        self.assertTrue(rt_exp.capture_on)
        self.assertIsNotNone(rt_exp.capture)
        self.assertTrue(rt_exp.capture_expire(now=10.0))
        self.assertFalse(rt_exp.capture_on)
        self.assertIsNone(rt_exp.capture)

        # 3. Role/weight/shadow input validation + observe_transfer/_world_decode hardening.
        self.assertFalse(rt_exp.set_role(123, "both"))
        self.assertFalse(rt_exp.set_role("http://127.0.0.1:9991", 123))
        st_bad_roles, _ = rt_exp.apply_roles({"http://127.0.0.1:9991": 123})
        self.assertEqual(st_bad_roles, 400)
        for bad_w in (True, False, "bad", None, -0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError, msg=f"set_weight should reject {bad_w!r}"):
                rt_exp.set_weight("http://127.0.0.1:9991", bad_w)
        with self.assertRaises(ValueError):
            rt_exp.shadow(123, "http://127.0.0.1:9991", k=1, max_s=1.0)
        with self.assertRaises(ValueError):
            rt_exp.shadow("http://127.0.0.1:9991", "http://127.0.0.1:9991", k=1, max_s=threading.TIMEOUT_MAX * 2.0)

        self.assertIsNone(rt_exp.world_transfer_bytes)
        self.assertIs(rt_exp._world_decode(rt_exp.reps, {}), rt_exp.reps[0])
        for bad_args in (
            (True, 1.0, 0, 1.0),
            (1024.0, 1.0, 0, 1.0),
            (0, 1.0, 0, 1.0),
            (1024, True, 0, 1.0),
            (1024, 0.0, 0, 1.0),
            (1024, float("nan"), 0, 1.0),
            (1024, 1.0, True, 1.0),
            (1024, 1.0, -1, 1.0),
            (1024, float("inf"), 0, 1.0),
        ):
            with self.assertRaises(ValueError, msg=f"observe_transfer should reject {bad_args!r}"):
                rt_exp.observe_transfer("a", "b", *bad_args)
        rt_exp.observe_transfer("a", "b", 1024, 0.5, 0, 100.0)

        # 4. resume_cut default ON + pure helper behavior (resumable, ResumeState, resume_plan, parse_tool_calls, ResumeOut).
        self.assertTrue(rt_exp.resume_cut)
        self.assertEqual(rt_exp.resumed_streams, 0)
        self.assertEqual(rt_exp.resume_failed, 0)
        self.assertTrue(router_mod.resumable({"messages": [{"role": "user", "content": "hi"}]}))
        self.assertFalse(router_mod.resumable({"messages": [{"role": "user", "content": "hi"}], "n": 2}))
        self.assertFalse(router_mod.resumable({"messages": [{"role": "user", "content": "hi"}], "logprobs": True}))
        self.assertFalse(
            router_mod.resumable({"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "json_object"}})
        )
        self.assertFalse(
            router_mod.resumable({"messages": [{"role": "user", "content": "hi"}], "tool_choice": "required"})
        )

        rs = router_mod.ResumeState()
        rs.feed(
            b'data: {"id":"chatcmpl-1","model":"m","created":1,"choices":[{"index":0,"delta":{"reasoning":"step1"}}]}\n\n'
        )
        plan = router_mod.resume_plan({"model": "m", "messages": [{"role": "user", "content": "hi"}]}, rs)
        self.assertEqual(plan["mode"], "reasoning")
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {"type": "object", "properties": {"count": {"type": "integer"}, "q": {"type": "string"}}},
                },
            }
        ]
        parsed_tc = router_mod.parse_tool_calls(
            "<tool_call><function=lookup><parameter=count>\n3\n</parameter><parameter=q>\n42\n</parameter></function></tool_call>",
            tools,
        )
        self.assertIsNotNone(parsed_tc)
        self.assertEqual(parsed_tc[0]["function"]["name"], "lookup")
        self.assertEqual(json.loads(parsed_tc[0]["function"]["arguments"]), {"count": 3, "q": "42"})
        emitted: list[bytes] = []
        ro = router_mod.ResumeOut(rs, "reasoning", tools, emitted.append, include_usage=True, model="m")
        ro.text(" more</think>\n\nanswer")
        ro.finish("stop", {"completion_tokens": 5}, 10, 2)
        joined = b"".join(emitted).decode("utf-8")
        self.assertIn('"reasoning": " more"', joined)
        self.assertIn('"content": "answer"', joined)
        self.assertIn('"router_resumed": true', joined)
        self.assertIn("data: [DONE]", joined)

        # 5. Loopback HTTP tests: admin 400 validation, capture_expire on POST, and no touch_home on refused.
        class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_dead:
            s_dead.bind(("127.0.0.1", 0))
            dead_port = s_dead.getsockname()[1]

        rt_http = router_mod.Router(
            [f"http://127.0.0.1:{dead_port}"],
            policy="least-homes",
            balance=12,
            block=16,
            min_match=2,
            home_ttl_s=180.0,
        )
        rt_http.reps[0].ready = True
        orig_touch = rt_http.touch_home
        touched = []
        rt_http.touch_home = lambda r, k: (touched.append((r.url, k)), orig_touch(r, k))
        proxy = _ThreadedHTTPServer(("127.0.0.1", 0), router_mod.make_handler(rt_http))
        proxy_url = f"http://127.0.0.1:{proxy.server_address[1]}"
        t_px = threading.Thread(target=proxy.serve_forever, daemon=True)
        t_px.start()
        try:
            def _post_raw(path: str, payload: dict) -> tuple[int, str]:
                req = urllib.request.Request(
                    f"{proxy_url}{path}",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=5.0) as resp:
                        return resp.status, resp.read().decode("utf-8", errors="replace")
                except urllib.error.HTTPError as e:
                    body = e.read().decode("utf-8", errors="replace")
                    e.close()
                    return e.code, body

            for path, payload in (
                ("/router/capture", {"on": True, "k": 0}),
                ("/router/capture", {"on": True, "k": True}),
                ("/router/capture", {"on": True, "k": 10**100}),
                ("/router/capture", {"on": True, "lease_s": "nan"}),
                ("/router/window", {"since": "nan"}),
                ("/router/shadow", {"url_a": "http://127.0.0.1:1", "url_b": "http://127.0.0.1:2", "k": 1, "max_s": 0}),
            ):
                code, _ = _post_raw(path, payload)
                self.assertEqual(code, 400, f"{path} {payload!r} should return 400, got {code}")

            rt_http.capture_set(True, k=2)
            with rt_http.lock:
                rt_http.capture_until = time.time() - 5.0

            prompt_refused = "R" * 64
            code_ref, _ = _post_raw(
                "/v1/chat/completions",
                {"model": "m", "messages": [{"role": "user", "content": prompt_refused}]},
            )
            self.assertEqual(code_ref, 503)

            keys_ref = router_mod.block_keys(prompt_refused, rt_http.block)
            self.assertGreaterEqual(len(keys_ref), rt_http.min_match)
            with rt_http.lock:
                self.assertFalse(rt_http.capture_on)
                self.assertIsNone(rt_http.capture)
                self.assertEqual(touched, [])
                self.assertEqual(len(rt_http.reps[0].outcomes), 0)
        finally:
            proxy.shutdown()
            proxy.server_close()
            t_px.join(timeout=2.0)

        # 6. repro.py home_ttl_s wiring (default 600, --resume-cut OFF, explicit 0 & float emitted, invalid fail-closed).
        for bname, extra_cli in (
            ("v1-current", []),
            ("v1-vllm-tp2-dflash2", []),
            ("v1-specpilot-tp2-dflash2", ["--allow-candidate"]),
        ):
            p = _run_repro(["--build", bname, *extra_cli, "--dry-run", "--mock-8xh100"])
            self.assertEqual(p.returncode, 0, f"{bname}: {p.stderr}")
            doc = json.loads(p.stdout)
            rcmd = doc["router_command"]
            idx = rcmd.index("--home-ttl-s")
            self.assertEqual(rcmd[idx + 1], "600", bname)
            self.assertNotIn("--resume-cut", rcmd, bname)

        p0 = _run_repro(["--build", "v1-current", "--router-home-ttl-s", "0", "--dry-run", "--mock-8xh100"])
        self.assertEqual(p0.returncode, 0, p0.stderr)
        rcmd0 = json.loads(p0.stdout)["router_command"]
        self.assertIn("--home-ttl-s", rcmd0)
        self.assertEqual(rcmd0[rcmd0.index("--home-ttl-s") + 1], "0")

        pf = _run_repro(["--build", "v1-current", "--router-home-ttl-s", "240.5", "--dry-run", "--mock-8xh100"])
        self.assertEqual(pf.returncode, 0, pf.stderr)
        rcmdf = json.loads(pf.stdout)["router_command"]
        self.assertEqual(rcmdf[rcmdf.index("--home-ttl-s") + 1], "240.5")

        for bad_cli in ("-1", "nan", "inf"):
            pbad = _run_repro(["--build", "v1-current", "--router-home-ttl-s", bad_cli, "--dry-run", "--mock-8xh100"])
            self.assertEqual(pbad.returncode, 2, f"--router-home-ttl-s {bad_cli} should fail")
            self.assertIn("home_ttl_s", pbad.stderr)

        manifest = json.loads((REPRO_DIR / "best_build.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            for idx, bad_val in enumerate((True, False, -1, "nan", "inf", "bad")):
                mp = Path(td) / f"bad_ttl_{idx}.json"
                raw = json.loads(json.dumps(manifest))
                raw["builds"]["v1-current"]["router"]["home_ttl_s"] = bad_val
                mp.write_text(json.dumps(raw), encoding="utf-8")
                pb = _run_repro(["--manifest", str(mp), "--build", "v1-current", "--dry-run", "--mock-8xh100"])
                self.assertEqual(pb.returncode, 2, f"manifest home_ttl_s={bad_val!r} should fail")
                self.assertIn("home_ttl_s", pb.stderr)

        # 7. NOW 15 v1-specpilot-tp2-dflash2 candidate guard, pinned base image + artifact SHAs, flags/env/router, release_notice.
        p_ref = _run_repro(["--build", "v1-specpilot-tp2-dflash2", "--dry-run", "--mock-8xh100"])
        self.assertEqual(p_ref.returncode, 2, "v1-specpilot-tp2-dflash2 must require --allow-candidate")
        self.assertIn("--allow-candidate", p_ref.stderr)

        p_sp2 = _run_repro(["--build", "v1-specpilot-tp2-dflash2", "--allow-candidate", "--dry-run", "--mock-8xh100"])
        self.assertEqual(p_sp2.returncode, 0, p_sp2.stderr)
        doc_sp2 = json.loads(p_sp2.stdout)
        self.assertEqual(doc_sp2["layout"], "4x2")
        self.assertEqual(len(doc_sp2["docker_commands"]), 4)
        cmd0 = doc_sp2["docker_commands"][0]
        self.assertIn(PINNED_VLLM_034_IMAGE, cmd0)
        for tok in (
            "--tp-size", "2",
            "--max-total-tokens", "1048576",
            "--max-mamba-cache-size", "128",
            "--mamba-radix-cache-strategy", "extra_buffer_lazy",
            "--linear-attn-prefill-backend", "flashinfer",
            "--linear-attn-decode-backend", "triton",
            "--mamba-track-interval", "256",
            "--mamba-max-states-per-path", "-1",
            "--tokenizer-worker-num", "4",
            "--skip-server-warmup",
            "--enable-cache-report",
            "SGLANG_TIMEOUT_KEEP_ALIVE=75",
            "SGLANG_HEALTH_CHECK_TIMEOUT=60",
        ):
            self.assertIn(tok, cmd0)
        rcmd_sp2 = doc_sp2["router_command"]
        self.assertEqual(rcmd_sp2[rcmd_sp2.index("--policy") + 1], "least-homes")
        self.assertEqual(rcmd_sp2[rcmd_sp2.index("--balance") + 1], "12")
        self.assertEqual(rcmd_sp2[rcmd_sp2.index("--ready-timeout") + 1], "7")
        self.assertEqual(rcmd_sp2[rcmd_sp2.index("--stall-s") + 1], "60")
        self.assertEqual(rcmd_sp2[rcmd_sp2.index("--home-ttl-s") + 1], "600")
        self.assertNotIn("--resume-cut", rcmd_sp2)

        sp_spec = manifest["builds"]["v1-specpilot-tp2-dflash2"]
        self.assertEqual(sp_spec["image"], PINNED_VLLM_034_IMAGE)
        sp_bundle = sp_spec.get("specpilot_bundle")
        self.assertEqual(
            sp_bundle,
            {
                "tag": "vllm/vllm-openai:v0.34.0",
                "status": "PINNED",
                "source_commit": "1058dc29481150e66ae11b8e8cf55ed60caf254a",
                "build_label": "Build-2.16-v2_opt",
                "venv_tar": "specpilot-venv-1058dc29.tar.zst",
                "venv_sha256": "ca42e245c9e97564b16a148d2fd4c9aa3e4a8da264c678ca5bfb1ae4dcfa7dec",
                "requirements_lock_sha256": "21cab6c9e7ba1f94a7f3936d470736338735af42436413864070c9548c7d786c",
                "trees_tar": "specpilot-trees-1058dc29-build2-a11-1302.tar.zst",
                "trees_sha256": "5ddc7919564ae542e16bc5bdb6a2393956bdc632c7f008d80228373fdc00a61f",
                "tree_sha16": "805643462863b7ab",
            },
        )

        rn = manifest.get("release_notice")
        self.assertIsInstance(rn, dict)
        self.assertTrue(rn.get("requires_user_review_before_customer"))
        self.assertEqual(rn.get("channel"), "private_release")
        self.assertEqual(rn["build"], manifest["default_build"])

    def test_router_resume_input_safety_and_vendored_bytes(self) -> None:
        """Vendored manifest bytes/schema validation and hardened router resume-cut paths."""
        import importlib.util
        import shutil

        # 1. verify_vendored_runtime enforces bytes, sha256 format, and manifest structure
        verified = repro.verify_vendored_runtime()
        router_path = REPRO_DIR / "runtime" / "router.py"
        expected_router_sha = repro.sha256_file(router_path)
        self.assertEqual(verified["router.py"], expected_router_sha)
        vend_meta = json.loads((REPRO_DIR / "runtime" / "VENDORED.json").read_text(encoding="utf-8"))
        self.assertEqual(vend_meta["files"]["router.py"]["bytes"], router_path.stat().st_size)
        self.assertEqual(vend_meta["files"]["router.py"]["sha256"], expected_router_sha)

        with tempfile.TemporaryDirectory() as td:
            rt_copy = Path(td) / "runtime"
            shutil.copytree(REPRO_DIR / "runtime", rt_copy)
            vpath = rt_copy / "VENDORED.json"
            base_meta = json.loads(vpath.read_text(encoding="utf-8"))
            self.assertEqual(repro.verify_vendored_runtime(rt_copy)["router.py"], expected_router_sha)

            # Exact bytes mismatch (+1 and -1) must fail even when sha256 is unchanged
            for delta in (1, -1):
                mut = json.loads(json.dumps(base_meta))
                mut["files"]["router.py"]["bytes"] = base_meta["files"]["router.py"]["bytes"] + delta
                vpath.write_text(json.dumps(mut, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "vendored bytes mismatch"):
                    repro.verify_vendored_runtime(rt_copy)

            # Invalid bytes types/values (bool, float, str, negative, None, missing) must fail
            for bad_bytes in (True, False, float(base_meta["files"]["router.py"]["bytes"]), "123", -1, None):
                mut = json.loads(json.dumps(base_meta))
                mut["files"]["router.py"]["bytes"] = bad_bytes
                vpath.write_text(json.dumps(mut, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "invalid vendored bytes"):
                    repro.verify_vendored_runtime(rt_copy)
            mut_missing = json.loads(json.dumps(base_meta))
            del mut_missing["files"]["router.py"]["bytes"]
            vpath.write_text(json.dumps(mut_missing, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "invalid vendored bytes"):
                repro.verify_vendored_runtime(rt_copy)

            # Invalid sha256 formats must fail
            for bad_sha in ("", "   ", "A" * 64, "g" * 64, "0" * 63, 123, None):
                mut = json.loads(json.dumps(base_meta))
                mut["files"]["router.py"]["sha256"] = bad_sha
                vpath.write_text(json.dumps(mut, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "invalid vendored sha256"):
                    repro.verify_vendored_runtime(rt_copy)

            # Malformed manifest containers, empty files map, traversal/empty names, and missing files must fail
            for bad_doc, rx in (
                ([], "invalid vendored manifest"),
                ({"files": ["router.py"]}, "empty files map"),
                ({"files": {}}, "empty files map"),
                ({"files": {"router.py": "bad"}}, "invalid vendored entry"),
                ({"files": {"": {"bytes": 1, "sha256": "0" * 64}}}, "invalid vendored filename"),
                ({"files": {".": {"bytes": 1, "sha256": "0" * 64}}}, "invalid vendored filename"),
                ({"files": {"..": {"bytes": 1, "sha256": "0" * 64}}}, "invalid vendored filename"),
                ({"files": {"../repro.py": {"bytes": 1, "sha256": "0" * 64}}}, "invalid vendored filename"),
                ({"files": {"sub/router.py": {"bytes": 1, "sha256": "0" * 64}}}, "invalid vendored filename"),
                ({"files": {"router.py": {"bytes": 1, "sha256": "0" * 65}}}, "invalid vendored sha256"),
                ({"files": {"missing_file.py": {"bytes": 1, "sha256": "0" * 64}}}, "missing vendored runtime file"),
            ):
                vpath.write_text(json.dumps(bad_doc), encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, rx):
                    repro.verify_vendored_runtime(rt_copy)

            # Zero-byte valid vendored file boundary (bytes == 0 must pass)
            empty_file = rt_copy / "empty.txt"
            empty_file.write_bytes(b"")
            zero_meta = json.loads(json.dumps(base_meta))
            zero_meta["files"]["empty.txt"] = {
                "bytes": 0,
                "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            }
            vpath.write_text(json.dumps(zero_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            repro.verify_vendored_runtime(rt_copy)
            empty_file.unlink()

            # Same-size different-bytes corruption must fail sha256 verification
            vpath.write_text(json.dumps(base_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            orig_router_bytes = (rt_copy / "router.py").read_bytes()
            flipped_router_bytes = bytes([orig_router_bytes[0] ^ 0x01]) + orig_router_bytes[1:]
            self.assertEqual(len(flipped_router_bytes), len(orig_router_bytes))
            (rt_copy / "router.py").write_bytes(flipped_router_bytes)
            with self.assertRaisesRegex(RuntimeError, "vendored sha256 mismatch"):
                repro.verify_vendored_runtime(rt_copy)

            # Missing manifest must fail
            vpath.unlink()
            with self.assertRaisesRegex(RuntimeError, "missing vendored manifest"):
                repro.verify_vendored_runtime(rt_copy)

        # 2. Load vendored router.py cleanly and verify resume-cut input/SSE/usage/disconnect safety
        rt_dir_str = str(REPRO_DIR / "runtime")
        inserted = rt_dir_str not in sys.path
        if inserted:
            sys.path.insert(0, rt_dir_str)
        try:
            spec = importlib.util.spec_from_file_location("_repro_vendored_router_test", router_path)
            assert spec is not None and spec.loader is not None
            rt_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(rt_mod)
        finally:
            if inserted and rt_dir_str in sys.path:
                sys.path.remove(rt_dir_str)

        # 2a. resumable() rejects bool and non-int n
        base_req = {"messages": [{"role": "user", "content": "hi"}]}
        self.assertTrue(rt_mod.resumable(dict(base_req)))
        self.assertTrue(rt_mod.resumable(dict(base_req, n=None)))
        self.assertTrue(rt_mod.resumable(dict(base_req, n=1)))
        for bad_n in (True, False, 1.0, 0, 2, "1", [1]):
            self.assertFalse(rt_mod.resumable(dict(base_req, n=bad_n)))

        # 2b. ResumeState.feed() tolerates malformed JSON/choices/delta/values
        rs = rt_mod.ResumeState()
        rs.feed(
            b"data: null\n"
            b"data: [1, 2]\n"
            b'data: {"choices": 123}\n'
            b'data: {"choices": "bad"}\n'
            b'data: {"choices": [null, 42, "s", {"delta": "bad"}, {"delta": ["x"]}, '
            b'{"delta": {"reasoning": 123, "reasoning_content": [1], "content": {"k": "v"}}}]}\n'
        )
        self.assertEqual(rs.reasoning, [])
        self.assertEqual(rs.content, [])
        self.assertFalse(rs.tool)
        rs.feed(
            b'data: {"id": "chatcmpl-1", "model": "m", "created": 9, '
            b'"choices": [{"delta": {"reasoning_content": "r1", "content": "c1"}}]}\n'
        )
        self.assertEqual(rs.rkey, "reasoning_content")
        self.assertEqual(rs.reasoning, ["r1"])
        self.assertEqual(rs.content, ["c1"])

        # 2c. resume_plan() preserves explicit max_completion_tokens=0
        plan_req = {"model": "m", "messages": [{"role": "user", "content": "q"}]}
        self.assertEqual(
            rt_mod.resume_plan(dict(plan_req, max_completion_tokens=0, max_tokens=100), rt_mod.ResumeState())["max_tokens"],
            0,
        )
        self.assertEqual(
            rt_mod.resume_plan(dict(plan_req, max_completion_tokens=None, max_tokens=100), rt_mod.ResumeState())["max_tokens"],
            100,
        )
        self.assertIsNone(
            rt_mod.resume_plan(dict(plan_req, max_completion_tokens=False, max_tokens=100), rt_mod.ResumeState())["max_tokens"]
        )

        # 2d. parse_tool_calls() tolerates malformed tools schemas
        tc_text = "<tool_call><function=f><parameter=x>\n42\n</parameter></function></tool_call>"
        for bad_tools in (
            123,
            True,
            "not-a-list",
            [{"function": {"name": "f", "parameters": "bad"}}],
            [{"function": {"name": "f", "parameters": {"properties": ["bad"]}}}],
            [{"function": {"name": "f", "parameters": {"properties": {"x": "string"}}}}],
        ):
            calls = rt_mod.parse_tool_calls(tc_text, bad_tools)
            self.assertIsNotNone(calls)
            self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"x": 42})
        str_tools = [{"function": {"name": "f", "parameters": {"properties": {"x": {"type": "string"}}}}}]
        self.assertEqual(
            json.loads(rt_mod.parse_tool_calls(tc_text, str_tools)[0]["function"]["arguments"]),
            {"x": "42"},
        )

        # 2e. ResumeOut.finish() sanitizes bool/non-int/negative completion_tokens and cached_tokens
        for bad_ct in (True, False, "bad", float("inf"), -3, [1]):
            sent: list[bytes] = []
            out = rt_mod.ResumeOut(rt_mod.ResumeState(), "content", None, sent.append, True, "m")
            out.finish("stop", {"completion_tokens": bad_ct}, n_prompt=5, n_gen=2)
            uchunks = [json.loads(b[6:]) for b in sent if b.startswith(b"data: {") and b'"usage"' in b]
            self.assertEqual(uchunks[0]["usage"]["completion_tokens"], 2)
            self.assertEqual(uchunks[0]["usage"]["total_tokens"], 7)

        for bad_cached in (True, False, -1, "2", 1.5):
            sent = []
            out = rt_mod.ResumeOut(rt_mod.ResumeState(), "content", None, sent.append, True, "m")
            out.finish(
                "stop",
                {"completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": bad_cached}},
                n_prompt=5,
                n_gen=2,
            )
            uchunks = [json.loads(b[6:]) for b in sent if b.startswith(b"data: {") and b'"usage"' in b]
            self.assertEqual(uchunks[0]["usage"]["completion_tokens"], 5)
            self.assertNotIn("prompt_tokens_details", uchunks[0]["usage"])

        sent_ok: list[bytes] = []
        out_ok = rt_mod.ResumeOut(rt_mod.ResumeState(), "content", None, sent_ok.append, True, "m")
        out_ok.finish(
            "stop",
            {"completion_tokens": 4, "prompt_tokens_details": {"cached_tokens": 10}},
            n_prompt=4,
            n_gen=2,
        )
        uchunks_ok = [json.loads(b[6:]) for b in sent_ok if b.startswith(b"data: {") and b'"usage"' in b]
        self.assertEqual(uchunks_ok[0]["usage"]["prompt_tokens_details"], {"cached_tokens": 4})

        # 2f. _resume_on() rejects non-list tokenize tokens and handles zero-budget disconnect
        class _FakeUp:
            def __init__(self, chunks: list[bytes], status: int = 200) -> None:
                self._chunks = list(chunks)
                self.status = status

            def read1(self, _n: int = 65536) -> bytes:
                return self._chunks.pop(0) if self._chunks else b""

        class _FakeConn:
            def __init__(self) -> None:
                self.closed = False
                self.sock = None

            def close(self) -> None:
                self.closed = True

        rt = rt_mod.Router(["http://127.0.0.1:9999"])
        r2 = rt.reps[0]

        def _make_handler() -> Any:
            cls = rt_mod.make_handler(rt)
            h = cls.__new__(cls)
            h.connection = None
            return h

        body_tok = {"model": "m", "messages": [{"role": "user", "content": "q"}], "max_tokens": 10}
        for resp_seq in (
            [{"tokens": "abc", "max_model_len": 128}],
            [[1, 2, 3]],
            [{"tokens": [1, 2], "max_model_len": 128}, {"tokens": "xy"}],
            [{"tokens": [1, 2], "max_model_len": 128}, ["not-dict"]],
        ):
            rs_tok = rt_mod.ResumeState()
            rs_tok.content.append("hi")
            h = _make_handler()
            it = iter(resp_seq)
            h._post_json = lambda _r, _p, _d, _it=it: next(_it)
            h._resume_stream = lambda *_a, **_kw: self.fail("_resume_stream must not run on non-list tokens")
            self.assertFalse(h._resume_on(r2, body_tok, rs_tok, lambda _b: None))

        h_zero = _make_handler()
        h_zero._post_json = lambda _r, _p, _d: {"tokens": [1, 2], "max_model_len": 128}

        def _broken_pipe(_b: bytes) -> None:
            raise BrokenPipeError("client disconnected")

        self.assertEqual(
            h_zero._resume_on(
                r2,
                {"model": "m", "messages": [{"role": "user", "content": "q"}], "max_completion_tokens": 0},
                rt_mod.ResumeState(),
                _broken_pipe,
            ),
            "gone",
        )

        # 2g. _resume_stream() ignores malformed SSE, rejects non-str finish_reason, and handles send disconnects
        h_st = _make_handler()
        sent_st: list[bytes] = []
        out_st = rt_mod.ResumeOut(rt_mod.ResumeState(), "content", None, sent_st.append, False, "m")
        conn1 = _FakeConn()
        chunks1 = [
            b"data: null\n"
            b"data: [1, 2]\n"
            b'data: {"choices": 99}\n'
            b'data: {"choices": [null, "bad", {"text": 123, "finish_reason": 456}]}\n'
            b'data: {"choices": [{"text": "hello", "finish_reason": "stop"}]}\n'
            b"data: [DONE]\n"
        ]
        with mock.patch.object(rt_mod, "open_url", return_value=(conn1, _FakeUp(chunks1))):
            self.assertTrue(h_st._resume_stream(r2, {}, out_st, [1], [], lambda _c: None, threading.Event()))
        self.assertTrue(conn1.closed)
        self.assertEqual(len(r2.streams), 0)
        payloads = [json.loads(b[6:]) for b in sent_st if b.startswith(b"data: {")]
        self.assertEqual(payloads[0]["choices"][0]["delta"], {"content": "hello"})
        self.assertEqual(payloads[1]["choices"][0]["finish_reason"], "stop")

        conn_ns = _FakeConn()
        out_ns = rt_mod.ResumeOut(rt_mod.ResumeState(), "content", None, lambda _b: None, False, "m")
        with mock.patch.object(
            rt_mod,
            "open_url",
            return_value=(conn_ns, _FakeUp([b'data: {"choices": [{"text": "ok", "finish_reason": 456}]}\ndata: [DONE]\n'])),
        ):
            self.assertFalse(h_st._resume_stream(r2, {}, out_ns, [1], [], lambda _c: None, threading.Event()))
        self.assertTrue(conn_ns.closed)
        self.assertEqual(len(r2.streams), 0)

        conn2 = _FakeConn()
        out_fail_txt = rt_mod.ResumeOut(rt_mod.ResumeState(), "content", None, _broken_pipe, False, "m")
        with mock.patch.object(
            rt_mod,
            "open_url",
            return_value=(conn2, _FakeUp([b'data: {"choices": [{"text": "hi", "finish_reason": "stop"}]}\n'])),
        ):
            self.assertEqual(
                h_st._resume_stream(r2, {}, out_fail_txt, [1], [], lambda _c: None, threading.Event()),
                "gone",
            )
        self.assertTrue(conn2.closed)
        self.assertEqual(len(r2.streams), 0)

        def _conn_reset(_b: bytes) -> None:
            raise ConnectionResetError("gone on finish")

        conn3 = _FakeConn()
        out_fail_fin = rt_mod.ResumeOut(rt_mod.ResumeState(), "content", None, _conn_reset, False, "m")
        with mock.patch.object(
            rt_mod,
            "open_url",
            return_value=(conn3, _FakeUp([b'data: {"choices": [{"text": "", "finish_reason": "stop"}]}\n'])),
        ):
            self.assertEqual(
                h_st._resume_stream(r2, {}, out_fail_fin, [1], [], lambda _c: None, threading.Event()),
                "gone",
            )
        self.assertTrue(conn3.closed)
        self.assertEqual(len(r2.streams), 0)

        # 2g. /router/roles rejects unhashable non-str role values with 400 (no TypeError),
        #     and relayed request with n=Infinity falls back to want_n=1 (no OverflowError).
        import email.message
        rt_roles = rt_mod.Router(["http://127.0.0.1:9999"])
        h_roles = object.__new__(rt_mod.make_handler(rt_roles))
        roles_raw = b'{"roles": {"http://127.0.0.1:9999": ["prefill"]}}'
        h_roles.command = "POST"
        h_roles.path = "/router/roles"
        h_roles.client_address = ("127.0.0.1", 12345)
        h_roles.headers = email.message.Message()
        h_roles.headers["Content-Length"] = str(len(roles_raw))
        role_replies = []
        h_roles._body = lambda _n: roles_raw
        h_roles._json = lambda code, doc, extra=(): role_replies.append((code, doc))
        h_roles._route()
        self.assertEqual(len(role_replies), 1)
        self.assertEqual(role_replies[0][0], 400)

        rt_cap = rt_mod.Router(["http://127.0.0.1:9999"])
        rt_cap.max_open = 1
        rt_cap.open = 1
        h_inf = object.__new__(rt_mod.make_handler(rt_cap))
        inf_raw = b'{"n": Infinity}'
        h_inf.command = "POST"
        h_inf.path = "/v1/chat/completions"
        h_inf.client_address = ("127.0.0.1", 12345)
        h_inf.headers = email.message.Message()
        h_inf.headers["Content-Length"] = str(len(inf_raw))
        inf_fails = []
        h_inf._body = lambda _n: inf_raw
        h_inf._fail = lambda code, msg, kind, extra=(): inf_fails.append((code, kind))
        h_inf._route()
        self.assertEqual(h_inf.want_n, 1)
        self.assertEqual(inf_fails, [(429, "RateLimitError")])


    def test_e126173a_resume_cut_default_on_and_fp8kv_rblock_guard(self) -> None:
        """Verify router resume_cut default-ON/env/CLI parity, /router/roles 200, cached_tokens=0, and SpecPilot FP8KV+RBLOCK guard."""
        import contextlib
        import email.message
        import importlib.util
        import io
        import threading

        router_path = REPRO_DIR / "runtime" / "router.py"
        spec_mod = importlib.util.spec_from_file_location("vendored_router_e126173a_test", router_path)
        assert spec_mod is not None and spec_mod.loader is not None
        rt_mod = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(rt_mod)

        # 1a. resume_cut_from_env(): unset/truthy/other => True; 0/false/no/off (any case/whitespace) => False.
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ROUTER_RESUME_CUT", None)
            self.assertTrue(rt_mod.resume_cut_from_env())
            self.assertTrue(rt_mod.Router(["http://127.0.0.1:9999"]).resume_cut)

        for on_val in ("", "   ", "1", "true", "TRUE", "yes", "on", "2", "falsehood", "off1", "00"):
            with mock.patch.dict(os.environ, {"ROUTER_RESUME_CUT": on_val}, clear=False):
                self.assertTrue(rt_mod.resume_cut_from_env(), f"expected True for ROUTER_RESUME_CUT={on_val!r}")
                self.assertTrue(
                    rt_mod.Router(["http://127.0.0.1:9999"]).resume_cut,
                    f"Router.__init__ expected True for ROUTER_RESUME_CUT={on_val!r}",
                )

        for off_val in ("0", "false", "FALSE", "False", "no", "NO", "off", "OFF", " 0 ", "\tfalse\n", "  No  ", " oFf "):
            with mock.patch.dict(os.environ, {"ROUTER_RESUME_CUT": off_val}, clear=False):
                self.assertFalse(rt_mod.resume_cut_from_env(), f"expected False for ROUTER_RESUME_CUT={off_val!r}")
                self.assertFalse(
                    rt_mod.Router(["http://127.0.0.1:9999"]).resume_cut,
                    f"Router.__init__ expected False for ROUTER_RESUME_CUT={off_val!r}",
                )

        # 1b. router.main() CLI BooleanOptionalAction + env precedence + --help.
        help_buf = io.StringIO()
        with contextlib.redirect_stdout(help_buf):
            with self.assertRaises(SystemExit) as cm_help:
                rt_mod.main(["--help"])
        self.assertEqual(cm_help.exception.code, 0)
        help_out = help_buf.getvalue()
        self.assertIn("--resume-cut", help_out)
        self.assertIn("--no-resume-cut", help_out)
        self.assertIn("0/false/no/off", help_out)

        class _StopAfterInit(Exception):
            pass

        def _capture_main_rt(argv: list[str], env_val: str | None) -> Any:
            captured: list[Any] = []

            def _fake_make_handler(rt_obj: Any) -> Any:
                captured.append(rt_obj)
                raise _StopAfterInit()

            class _NoopThread:
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    pass

                def start(self) -> None:
                    pass

            with mock.patch.dict(os.environ, {}, clear=False):
                if env_val is None:
                    os.environ.pop("ROUTER_RESUME_CUT", None)
                else:
                    os.environ["ROUTER_RESUME_CUT"] = env_val
                with (
                    mock.patch.object(rt_mod, "_raise_nofile", lambda _n: None),
                    mock.patch.object(threading, "Thread", _NoopThread),
                    mock.patch.object(rt_mod, "make_handler", _fake_make_handler),
                ):
                    with self.assertRaises(_StopAfterInit):
                        rt_mod.main(["--replicas", "http://127.0.0.1:9999", *argv])
            self.assertEqual(len(captured), 1)
            return captured[0]

        for argv, env_val, expected in (
            ([], None, True),
            (["--no-resume-cut"], None, False),
            (["--no-resume-cut"], "1", False),
            ([], "0", False),
            ([], " FALSE ", False),
            ([], "no", False),
            ([], "off", False),
            (["--resume-cut"], "0", True),
            (["--resume-cut"], "off", True),
            ([], "yes", True),
            ([], "", True),
        ):
            rt_cli = _capture_main_rt(argv, env_val)
            self.assertIs(
                rt_cli.resume_cut,
                expected,
                f"router.main({argv!r}) with ROUTER_RESUME_CUT={env_val!r} expected {expected}",
            )

        # 1c. Valid POST /router/roles -> 200 and updates replica roles + pd_mode; ResumeOut.finish cached_tokens=0 emits details.
        rt_roles_ok = rt_mod.Router(["http://127.0.0.1:9998", "http://127.0.0.1:9999"])
        for rep in rt_roles_ok.reps:
            rep.ready = True
        h_roles_ok = object.__new__(rt_mod.make_handler(rt_roles_ok))
        ok_raw = b'{"roles": {"http://127.0.0.1:9998": "prefill", "http://127.0.0.1:9999": "decode"}}'
        h_roles_ok.command = "POST"
        h_roles_ok.path = "/router/roles"
        h_roles_ok.client_address = ("127.0.0.1", 12345)
        h_roles_ok.headers = email.message.Message()
        h_roles_ok.headers["Content-Length"] = str(len(ok_raw))
        ok_replies: list[tuple[int, dict[str, Any]]] = []
        h_roles_ok._body = lambda _n: ok_raw
        h_roles_ok._json = lambda code, doc, extra=(): ok_replies.append((code, doc))
        h_roles_ok._route()
        self.assertEqual(len(ok_replies), 1)
        self.assertEqual(ok_replies[0][0], 200)
        self.assertEqual(
            ok_replies[0][1]["roles"],
            {"http://127.0.0.1:9998": "prefill", "http://127.0.0.1:9999": "decode"},
        )
        self.assertIs(ok_replies[0][1]["pd_mode"], True)
        self.assertEqual(rt_roles_ok.reps[0].role, "prefill")
        self.assertEqual(rt_roles_ok.reps[1].role, "decode")

        sent_zero: list[bytes] = []
        out_zero = rt_mod.ResumeOut(rt_mod.ResumeState(), "content", None, sent_zero.append, True, "m")
        out_zero.finish(
            "stop",
            {"completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 0}},
            n_prompt=10,
            n_gen=3,
        )
        zero_payloads = [json.loads(b[6:]) for b in sent_zero if b.startswith(b"data: {")]
        zero_usage = [p["usage"] for p in zero_payloads if "usage" in p]
        self.assertEqual(len(zero_usage), 1)
        self.assertEqual(
            zero_usage[0],
            {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "router_resumed": True,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
        )

        sent_clamp: list[bytes] = []
        out_clamp = rt_mod.ResumeOut(rt_mod.ResumeState(), "content", None, sent_clamp.append, True, "m")
        out_clamp.finish(
            "stop",
            {"completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 25}},
            n_prompt=10,
            n_gen=2,
        )
        clamp_usage = [json.loads(b[6:])["usage"] for b in sent_clamp if b.startswith(b"data: {") and "usage" in json.loads(b[6:])]
        self.assertEqual(clamp_usage[0]["prompt_tokens_details"], {"cached_tokens": 10})

        for bad_cached in (-1, True, "0"):
            sent_bad: list[bytes] = []
            out_bad = rt_mod.ResumeOut(rt_mod.ResumeState(), "content", None, sent_bad.append, True, "m")
            out_bad.finish(
                "stop",
                {"completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": bad_cached}},
                n_prompt=10,
                n_gen=2,
            )
            bad_usage = [json.loads(b[6:])["usage"] for b in sent_bad if b.startswith(b"data: {") and "usage" in json.loads(b[6:])]
            self.assertNotIn("prompt_tokens_details", bad_usage[0], f"bad cached_tokens={bad_cached!r} must be omitted")

        # 2a. _extract_last_cli_flag & _effective_kv_cache_dtype boundary and precedence checks.
        for args_list, exp in (
            (["--kv-cache-dtype", "fp8_e4m3", "--other", "1"], "fp8_e4m3"),
            (["--first", "1", "--kv-cache-dtype", "fp8_e4m3", "--last", "2"], "fp8_e4m3"),
            (["--first", "1", "--kv-cache-dtype", "fp8_e4m3"], "fp8_e4m3"),
            (["--kv-cache-dtype=fp8_e4m3", "--other=1"], "fp8_e4m3"),
            (["--first=1", "--kv-cache-dtype=fp8_e4m3", "--last=2"], "fp8_e4m3"),
            (["--first=1", "--kv-cache-dtype=fp8_e4m3"], "fp8_e4m3"),
            (["--kv-cache-dtype", "fp8_e4m3", "--other", "1", "--kv-cache-dtype", "auto"], "auto"),
            (["--kv-cache-dtype=auto", "--other=1", "--kv-cache-dtype=FP8_E4M3"], "FP8_E4M3"),
            (["--kv-cache-dtype= fp8_e4m3 "], "fp8_e4m3"),
            (["--kv-cache-dtype", " fp8_e4m3 "], "fp8_e4m3"),
            (["--other", "1", "--kv-cache-dtype"], None),
            (["--kv-cache-dtype", "fp8_e4m3", "--kv-cache-dtype"], "fp8_e4m3"),
            (["--kv-cache-dtype", "--kv-cache-dtype=auto"], "--kv-cache-dtype=auto"),
            (["--kv-cache-dtype", "--kv-cache-dtype", "auto"], "--kv-cache-dtype"),
        ):
            self.assertEqual(repro._extract_last_cli_flag(args_list, "--kv-cache-dtype"), exp)

        self.assertEqual(
            repro._effective_kv_cache_dtype(
                {"engine": "specpilot", "kv_cache_dtype": "fp8_e4m3", "extra_engine_args": ["--kv-cache-dtype", "auto"]}
            ),
            "fp8_e4m3",
        )
        self.assertEqual(
            repro._effective_kv_cache_dtype(
                {"engine": "specpilot", "kv_cache_dtype": "auto", "speculative_extra_args": ["--kv-cache-dtype=FP8_E4M3"]}
            ),
            "fp8_e4m3",
        )
        self.assertEqual(
            repro._effective_kv_cache_dtype(
                {
                    "engine": "specpilot",
                    "speculative_extra_args": ["--kv-cache-dtype", "fp8_e4m3"],
                    "extra_engine_args": ["--kv-cache-dtype=auto"],
                }
            ),
            "auto",
        )

        # 2b. SpecPilot FP8KV + RBLOCK=1 requires SPECPILOT_PACKED_FP8_KV=1 (unset defaults to 1).
        manifest = REPRO_DIR / "best_build.json"
        # v1-specpilot-tp2-dflash2 sets RBLOCK=1 and PACKED_FP8_KV=0: default BF16/auto OK; fp8_e4m3/FP8_E4M3/fp8_e5m2 rejected.
        repro.load_and_validate_build(manifest, "v1-specpilot-tp2-dflash2", allow_candidate=True)
        repro.load_and_validate_build(
            manifest, "v1-specpilot-tp2-dflash2", allow_candidate=True, kv_cache_dtype_override="auto"
        )
        for bad_kv in ("fp8_e4m3", "FP8_E4M3", "fp8_e5m2"):
            with self.assertRaises(ValueError) as cm_kv:
                repro.load_and_validate_build(
                    manifest, "v1-specpilot-tp2-dflash2", allow_candidate=True, kv_cache_dtype_override=bad_kv
                )
            self.assertIn("SPECPILOT_PACKED_FP8_KV=1", str(cm_kv.exception))

        # Enabling SPECPILOT_PACKED_FP8_KV=1 or disabling SPECPILOT_D8R3_RBLOCK=0 allows fp8_e4m3.
        repro.load_and_validate_build(
            manifest,
            "v1-specpilot-tp2-dflash2",
            allow_candidate=True,
            kv_cache_dtype_override="fp8_e4m3",
            env_overrides=["SPECPILOT_PACKED_FP8_KV=1"],
        )
        repro.load_and_validate_build(
            manifest,
            "v1-specpilot-tp2-dflash2",
            allow_candidate=True,
            kv_cache_dtype_override="fp8_e4m3",
            env_overrides=["SPECPILOT_D8R3_RBLOCK=0"],
        )

        # v1-specpilot-dflash2 has RBLOCK=1 and PACKED_FP8_KV unset (defaults to 1): allowed unless explicitly set non-1.
        repro.load_and_validate_build(
            manifest, "v1-specpilot-dflash2", allow_candidate=True, kv_cache_dtype_override="fp8_e4m3"
        )
        for bad_packed in ("0", "", "false"):
            with self.assertRaises(ValueError) as cm_pk:
                repro.load_and_validate_build(
                    manifest,
                    "v1-specpilot-dflash2",
                    allow_candidate=True,
                    kv_cache_dtype_override="fp8_e4m3",
                    env_overrides=[f"SPECPILOT_PACKED_FP8_KV={bad_packed}"],
                )
            self.assertIn("SPECPILOT_PACKED_FP8_KV=1", str(cm_pk.exception))

        # Non-specpilot build (sglang v1-sglang100-candidate) is unaffected.
        repro.load_and_validate_build(
            manifest,
            "v1-sglang100-candidate",
            allow_candidate=True,
            kv_cache_dtype_override="fp8_e4m3",
            env_overrides=["SPECPILOT_D8R3_RBLOCK=1", "SPECPILOT_PACKED_FP8_KV=0"],
        )

        # Custom manifests with extra_engine_args / speculative_extra_args at first/mid/last positions.
        with tempfile.TemporaryDirectory(prefix="repro-fp8kv-guard-") as td:
            raw_m = json.loads(manifest.read_text(encoding="utf-8"))
            for idx, (field, drop_explicit, arg_list) in enumerate(
                (
                    ("extra_engine_args", True, ["--kv-cache-dtype", "fp8_e4m3", "--other", "1"]),
                    ("extra_engine_args", True, ["--first", "1", "--kv-cache-dtype", "fp8_e4m3", "--last", "2"]),
                    ("extra_engine_args", True, ["--first", "1", "--kv-cache-dtype=FP8_E4M3"]),
                    ("speculative_extra_args", False, ["--first", "1", "--kv-cache-dtype=fp8_e4m3", "--last", "2"]),
                )
            ):
                m_copy = json.loads(json.dumps(raw_m))
                if drop_explicit:
                    m_copy["builds"]["v1-specpilot-tp2-dflash2"].pop("kv_cache_dtype", None)
                m_copy["builds"]["v1-specpilot-tp2-dflash2"][field] = list(arg_list)
                mp = Path(td) / f"bad-{idx}.json"
                mp.write_text(json.dumps(m_copy), encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"{field}={arg_list!r} must be rejected"):
                    repro.load_and_validate_build(mp, "v1-specpilot-tp2-dflash2", allow_candidate=True)
                repro.load_and_validate_build(
                    mp,
                    "v1-specpilot-tp2-dflash2",
                    allow_candidate=True,
                    env_overrides=["SPECPILOT_PACKED_FP8_KV=1"],
                )

            # When explicit kv_cache_dtype="auto" is set, extra_engine_args --kv-cache-dtype is stripped by build_replica_cmd.
            m_stripped = json.loads(json.dumps(raw_m))
            m_stripped["builds"]["v1-specpilot-tp2-dflash2"]["extra_engine_args"] = [
                "--kv-cache-dtype",
                "fp8_e4m3",
            ]
            mp_stripped = Path(td) / "ok-stripped-extra.json"
            mp_stripped.write_text(json.dumps(m_stripped), encoding="utf-8")
            repro.load_and_validate_build(mp_stripped, "v1-specpilot-tp2-dflash2", allow_candidate=True)

            # Last-wins auto after fp8_e4m3 (with kv_cache_dtype unset) passes even with PACKED_FP8_KV=0.
            m_ok = json.loads(json.dumps(raw_m))
            m_ok["builds"]["v1-specpilot-tp2-dflash2"].pop("kv_cache_dtype", None)
            m_ok["builds"]["v1-specpilot-tp2-dflash2"]["extra_engine_args"] = [
                "--kv-cache-dtype",
                "fp8_e4m3",
                "--kv-cache-dtype",
                "auto",
            ]
            mp_ok = Path(td) / "ok-last-wins.json"
            mp_ok.write_text(json.dumps(m_ok), encoding="utf-8")
            repro.load_and_validate_build(mp_ok, "v1-specpilot-tp2-dflash2", allow_candidate=True)

            # CLI dry-run enforces guard fail-closed (rc=2) and passes with SPECPILOT_PACKED_FP8_KV=1.
            p_bad = _run_repro(
                [
                    "--build",
                    "v1-specpilot-tp2-dflash2",
                    "--allow-candidate",
                    "--kv-cache-dtype",
                    "fp8_e4m3",
                    "--dry-run",
                    "--mock-8xh100",
                    "--workdir",
                    td,
                ]
            )
            self.assertEqual(p_bad.returncode, 2, f"CLI dry-run should reject fp8_e4m3+RBLOCK+PACKED=0: {p_bad.stderr}")
            self.assertIn("SPECPILOT_PACKED_FP8_KV=1", p_bad.stderr)

            p_good = _run_repro(
                [
                    "--build",
                    "v1-specpilot-tp2-dflash2",
                    "--allow-candidate",
                    "--kv-cache-dtype",
                    "fp8_e4m3",
                    "--env",
                    "SPECPILOT_PACKED_FP8_KV=1",
                    "--dry-run",
                    "--mock-8xh100",
                    "--workdir",
                    td,
                ]
            )
            self.assertEqual(p_good.returncode, 0, f"CLI dry-run should accept fp8_e4m3+PACKED=1: {p_good.stderr}")

    def test_revendor_e0502283_least_homes_work_policy_and_repro_wiring(self) -> None:
        """Vendored router.py carries default-OFF least-homes-work and repro.py wires CLI/sticky checks."""
        import importlib.util

        manifest = REPRO_DIR / "best_build.json"

        # 1. Default-OFF: manifest defaults stay least-homes, never least-homes-work.
        for bname, allow_cand in (
            ("v1-current", False),
            ("v1-specpilot-tp2-dflash2", True),
        ):
            _, default_spec = repro.load_and_validate_build(manifest, bname, allow_candidate=allow_cand)
            self.assertEqual(default_spec["router"]["policy"], "least-homes", bname)

        # 2. load_and_validate_build + build_router_cmd accept least-homes-work and reject invalid policies.
        _, lhw_spec = repro.load_and_validate_build(
            manifest,
            "v1-current",
            copies_override=1,
            router_policy_override="least-homes-work",
        )
        self.assertEqual(lhw_spec["router"]["policy"], "least-homes-work")
        with self.assertRaisesRegex(ValueError, r"unsupported router policy"):
            repro.load_and_validate_build(
                manifest,
                "v1-current",
                copies_override=1,
                router_policy_override="least-homes-bogus",
            )
        rcmd = repro.build_router_cmd(
            lhw_spec,
            ["http://127.0.0.1:8100"],
            runtime_dir=REPRO_DIR / "runtime",
            router_plan=None,
            use_numactl=False,
        )
        self.assertEqual(rcmd[rcmd.index("--policy") + 1], "least-homes-work")

        # CLI --dry-run accepts --router-policy least-homes-work and emits --policy least-homes-work.
        p_dry = _run_repro(
            [
                "--build",
                "v1-current",
                "--router-policy",
                "least-homes-work",
                "--dry-run",
                "--mock-8xh100",
            ]
        )
        self.assertEqual(p_dry.returncode, 0, p_dry.stderr)
        dry_doc = json.loads(p_dry.stdout)
        dry_rcmd = dry_doc["router_command"]
        self.assertEqual(dry_rcmd[dry_rcmd.index("--policy") + 1], "least-homes-work")

        # 3. Fail-closed sticky_ok verification under least-homes-work (picks_by_score == 0 must fail).
        for case_name, stats_payload, expect_ok in (
            (
                "lhw_healthy",
                {
                    "truncated_streams": 0,
                    "replicas": [
                        {"ready": True, "picks_by_score": 4, "picks_by_work": 4, "stalls": 0, "homes": 2}
                    ],
                },
                True,
            ),
            (
                "lhw_zero_score",
                {
                    "truncated_streams": 0,
                    "replicas": [
                        {"ready": True, "picks_by_score": 0, "picks_by_work": 8, "stalls": 0, "homes": 2}
                    ],
                },
                False,
            ),
        ):
            with tempfile.TemporaryDirectory() as td:
                wd = Path(td)
                (wd / "logs").mkdir()
                mname = str(lhw_spec["served_model_name"])

                def _fake_get(url: str, timeout_s: float = 10.0) -> tuple[int, str]:
                    if url.endswith("/metrics"):
                        return 200, "vllm:num_requests_finished 10\n"
                    if url.endswith("/v1/models"):
                        return 200, json.dumps({"data": [{"id": mname}]})
                    if url.endswith("/router/stats"):
                        return 200, json.dumps(stats_payload)
                    raise AssertionError(f"unexpected GET {url}")

                def _fake_post(_url: str, _payload: dict[str, Any], timeout_s: float = 120.0) -> tuple[int, dict[str, Any]]:
                    return 200, {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

                def _fake_sse(_url: str, _payload: dict[str, Any], timeout_s: float = 120.0) -> dict[str, Any]:
                    return {"ok": True, "chunks": 2, "finish_reason": "stop", "saw_done": True, "error": None}

                with (
                    mock.patch.object(repro, "http_get_text", side_effect=_fake_get),
                    mock.patch.object(repro, "http_post_json", side_effect=_fake_post),
                    mock.patch.object(repro, "http_post_sse", side_effect=_fake_sse),
                    mock.patch.object(
                        repro.check_copies,
                        "check",
                        return_value={"ok": True, "copies_live": 1, "copies_expected": 1},
                    ),
                ):
                    ver = repro.run_verification(
                        lhw_spec,
                        router_url="http://127.0.0.1:18000",
                        replica_urls=["http://127.0.0.1:18100"],
                        workdir=wd,
                    )
                self.assertEqual(ver["router_stats"]["ok"], expect_ok, f"{case_name}: {ver['router_stats']}")
                self.assertEqual(ver["ok"], expect_ok, case_name)

        # 4. End-to-end mock clean-box rehearsal under --router-policy least-homes-work.
        with tempfile.TemporaryDirectory() as td:
            _, _, p_mock = _run_repro_with_port_retry(
                lambda base_port, wd: [
                    "--build",
                    "v1-current",
                    "--copies",
                    "2",
                    "--router-policy",
                    "least-homes-work",
                    "--port",
                    str(base_port),
                    "--base-port",
                    str(base_port + 1),
                    "--workdir",
                    str(wd),
                    "--mock-clean-box",
                ],
                port_count=4,
                workdir_root=Path(td),
            )
            self.assertEqual(p_mock.returncode, 0, f"stderr:\n{p_mock.stderr}\nstdout:\n{p_mock.stdout}")
            receipt = json.loads(p_mock.stdout)
            self.assertTrue(receipt["ok"], receipt)
            rstats = receipt["verification"]["router_stats"]
            self.assertTrue(rstats["ok"], rstats)
            self.assertEqual(rstats["policy"], "least-homes-work")
            self.assertGreater(rstats["picks_by_score"], 0)
            self.assertGreater(rstats["homes_total"], 0)
            self.assertEqual(rstats["stalls_total"], 0)

        # 5. Direct vendored router.py least-homes-work behavior & CLI checks.
        router_path = REPRO_DIR / "runtime" / "router.py"
        spec_mod = importlib.util.spec_from_file_location("vendored_router_lhw_test", router_path)
        if spec_mod is None or spec_mod.loader is None:
            self.fail(f"failed to load {router_path}")
        router_mod = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(router_mod)

        # 5a. CLI rejects negative --work-open-weight and accepts least-homes-work in --help.
        p_neg = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                "import sys; sys.path.insert(0, sys.argv[1]); import router; raise SystemExit(router.main(sys.argv[2:]))",
                str(router_path.parent),
                "--replicas",
                "http://127.0.0.1:8100",
                "--policy",
                "least-homes-work",
                "--work-open-weight",
                "-1",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(p_neg.returncode, 0)
        self.assertIn("--work-open-weight", p_neg.stderr)

        # 5b. HoL-aware cold placement minimizes open_prefill + work_open_weight * open and releases on TTFT.
        now = [100.0]
        rt = router_mod.Router(
            ["http://127.0.0.1:9100", "http://127.0.0.1:9101"],
            policy="least-homes-work",
            balance=8,
            block=32,
            min_match=1,
            home_ttl_s=60.0,
            work_open_weight=500,
            clock=lambda: now[0],
        )
        for rep in rt.reps:
            rep.ready = True
        body_a = {"messages": [{"role": "user", "content": "A" * 2048}]}
        body_b = {"messages": [{"role": "user", "content": "B" * 128}]}
        r1, keys1, _, work1 = rt.pick_with_work(body_a)
        self.assertIsNotNone(r1)
        self.assertGreater(work1, 0)
        self.assertEqual(r1.open_prefill, work1)
        self.assertEqual(r1.by_work, 1)
        # Release r1's open count is still 1, open_prefill is large; next cold request must pick the other replica.
        r2, _, _, work2 = rt.pick_with_work(body_b)
        self.assertIsNotNone(r2)
        self.assertIsNot(r2, r1)
        self.assertGreater(work2, 0)
        self.assertEqual(r2.open_prefill, work2)
        # Active home hit for body_a stays sticky on r1 and increments by_score.
        rt.prefill_done(r1, work1)
        self.assertEqual(r1.open_prefill, 0)
        rt.done(r1)
        rt.prefill_done(r2, work2)
        rt.done(r2)
        r1_hit, _, _, work1_hit = rt.pick_with_work(body_a)
        self.assertIs(r1_hit, r1)
        self.assertEqual(r1.by_score, 1)
        self.assertLess(work1_hit, 32)
        self.assertLess(work1_hit, work1)
        rt.prefill_done(r1_hit, work1_hit)
        rt.done(r1_hit)

        # Even with equal open=0, a replica with pending open_prefill loses cold placement to an idle peer.
        rt_hol = router_mod.Router(
            ["http://127.0.0.1:9200", "http://127.0.0.1:9201"],
            policy="least-homes-work",
            balance=8,
            block=32,
            min_match=1,
            home_ttl_s=60.0,
            work_open_weight=500,
            clock=lambda: now[0],
        )
        for rep in rt_hol.reps:
            rep.ready = True
        rt_hol.reps[0].open_prefill = 4000
        rt_hol.reps[1].open_prefill = 0
        r_hol, _, _, w_hol = rt_hol.pick_with_work({"messages": [{"role": "user", "content": "C" * 128}]})
        self.assertIs(r_hol, rt_hol.reps[1])
        self.assertGreater(w_hol, 0)
        rt_hol.prefill_done(r_hol, w_hol)
        rt_hol.done(r_hol)

        # 5c. Stale-home spill: after TTL expiry (stats() refreshes homes), skewed replica spills & drops stale key.
        rt_spill = router_mod.Router(
            ["http://127.0.0.1:9300", "http://127.0.0.1:9301"],
            policy="least-homes-work",
            balance=8,
            block=32,
            min_match=1,
            home_ttl_s=10.0,
            work_open_weight=500,
            clock=lambda: now[0],
        )
        for rep in rt_spill.reps:
            rep.ready = True
        stale_body = {"messages": [{"role": "user", "content": "S" * 128}]}
        rs0, s_keys, _, s_w = rt_spill.pick_with_work(stale_body)
        rt_spill.prefill_done(rs0, s_w)
        rt_spill.done(rs0)
        peer = rt_spill.reps[1] if rs0 is rt_spill.reps[0] else rt_spill.reps[0]
        # Advance past TTL -> stats() prunes expired homes under least-homes-work.
        now[0] += 20.0
        st_after = rt_spill.stats()
        self.assertEqual(st_after["replicas"][0]["homes"] + st_after["replicas"][1]["homes"], 0)
        # Re-add 2 fresh homes on rs0 so len(rs0.homes) > len(peer.homes) + 1 while rs0 still holds stale block key.
        rs0.remember_home("fresh_home_1", now[0])
        rs0.remember_home("fresh_home_2", now[0])
        rs_next, _, _, w_next = rt_spill.pick_with_work(stale_body)
        self.assertIs(rs_next, peer)
        self.assertEqual(peer.by_work, 1)
        self.assertNotIn(s_keys[0], rs0.blocks)
        rt_spill.prefill_done(rs_next, w_next)
        rt_spill.done(rs_next)

        # 5d. Stock pool pick_stock supports least-homes-work (open_prefill + homes).
        rt_stk = router_mod.Router(
            ["http://127.0.0.1:9400"],
            stock_urls=["http://127.0.0.1:9500", "http://127.0.0.1:9501"],
            policy="least-homes-work",
            balance=8,
            block=32,
            min_match=1,
            home_ttl_s=60.0,
            work_open_weight=500,
            clock=lambda: now[0],
        )
        for rep in rt_stk.reps + rt_stk.stock_reps:
            rep.ready = True
        sr1, _, _, sw1 = rt_stk.pick_stock(body_a)
        self.assertIn(sr1, rt_stk.stock_reps)
        self.assertGreater(sw1, 0)
        self.assertEqual(sr1.open_prefill, sw1)
        self.assertEqual(len(sr1.homes), 1)
        rt_stk.prefill_done(sr1, sw1)
        rt_stk.done(sr1)

    def test_engine_keeper_restarts_dead_and_hung_copies(self) -> None:
        import repro as _repro

        class P:
            pid = 2 ** 30

            def __init__(self) -> None:
                self.rc = None

            def poll(self):
                return self.rc

        now, up, spawned, removed = [0.0], {0: True, 1: True}, [], []
        procs = [P(), P()]

        def spawn(i):
            spawned.append(i)
            return P()

        with mock.patch.object(_repro, "terminate_process_group", lambda *a, **k: None):
            k = _repro.EngineKeeper([["x"], ["x"]], ["u", "u"], procs, [None, None], ready_path="/health", spawn=spawn,
                                    remove=removed.append, healthy=lambda i: up[i], clock=lambda: now[0])
            k.tick()
            self.assertEqual((spawned, removed), ([], []))
            procs[1].rc, up[1] = 137, False             # copy 1 is killed
            k.tick(); now[0] = 4.0; k.tick()
            self.assertEqual((spawned, removed), ([], [1]))
            now[0] = 6.0; k.tick()
            self.assertEqual(spawned, [1])
            now[0] = 900.0; k.tick()                    # still booting: left alone
            self.assertEqual(spawned, [1])
            up[1] = True; k.tick(); up[0] = False       # copy 0 stops answering
            now[0] = 1000.0; k.tick()
            self.assertEqual(removed, [1])
            now[0] = 1100.0; k.tick(); now[0] = 1106.0; k.tick()
            self.assertEqual((spawned, removed, k.restarts), ([1, 0], [1, 0], 2))

    def test_schedule_policy_and_work_open_weight_parity(self) -> None:
        manifest = json.loads((REPRO_DIR / "best_build.json").read_text(encoding="utf-8"))

        # 1. Only the release build sets --schedule-policy; none sets --work-open-weight.
        for bname, entry in manifest["builds"].items():
            extra = ["--allow-candidate"] if entry.get("status") == "candidate" else []
            if entry.get("target_overlay"):
                extra += ["--target-overlay-dir", str(REPRO_DIR)]
            p = _run_repro(["--build", bname, *extra, "--dry-run", "--mock-8xh100"])
            self.assertEqual(p.returncode, 0, f"{bname}: {p.stderr}")
            plan = json.loads(p.stdout)
            for cmd in plan["docker_commands"]:
                if bname == "v1-sp-4x2-fp8kv-u164":
                    self.assertEqual(cmd[cmd.index("--schedule-policy") + 1], "hrrn")
                else:
                    self.assertNotIn("--schedule-policy", cmd, bname)
            self.assertNotIn("--work-open-weight", plan["router_command"], bname)

        # 2. --schedule-policy works on SpecPilot and SGLang builds via CLI and manifest.
        for bname, extra in (
            ("v1-specpilot-tp2-dflash2", ["--allow-candidate"]),
            ("v1-specpilot-dflash2", []),
            ("v1-sglang100-candidate", ["--allow-candidate"]),
        ):
            p = _run_repro(
                ["--build", bname, *extra, "--schedule-policy", "hrrn", "--dry-run", "--mock-8xh100"]
            )
            self.assertEqual(p.returncode, 0, f"{bname}: {p.stderr}")
            plan = json.loads(p.stdout)
            for cmd in plan["docker_commands"]:
                self.assertEqual(cmd.count("--schedule-policy"), 1, f"{bname}: {cmd}")
                self.assertEqual(cmd[cmd.index("--schedule-policy") + 1], "hrrn", bname)

        # Stripping whitespace and deduplicating --schedule-policy from extra_engine_args & speculative_extra_args.
        with tempfile.TemporaryDirectory() as td:
            m_dup = Path(td) / "manifest_dup_sp.json"
            m_data = json.loads(json.dumps(manifest))
            m_data["builds"]["v1-specpilot-dflash2"]["speculative_extra_args"] = [
                *m_data["builds"]["v1-specpilot-dflash2"].get("speculative_extra_args", []),
                "--schedule-policy",
                "fcfs",
            ]
            m_data["builds"]["v1-specpilot-dflash2"]["extra_engine_args"] = [
                *m_data["builds"]["v1-specpilot-dflash2"].get("extra_engine_args", []),
                "--schedule-policy=lpm",
            ]
            m_data["builds"]["v1-sglang100-candidate"]["extra_engine_args"] = [
                *m_data["builds"]["v1-sglang100-candidate"].get("extra_engine_args", []),
                "--schedule-policy",
                "fcfs",
            ]
            m_dup.write_text(json.dumps(m_data), encoding="utf-8")

            for bname, allow_cand in (("v1-specpilot-dflash2", False), ("v1-sglang100-candidate", True)):
                _, sp_spec = repro.load_and_validate_build(
                    m_dup,
                    bname,
                    allow_candidate=allow_cand,
                    schedule_policy_override="  hrrn  ",
                )
                self.assertEqual(sp_spec["schedule_policy"], "hrrn")
                plan = repro.build_dry_run_plan(
                    bname,
                    sp_spec,
                    vendored_sha={},
                    workdir=Path(td) / f"wd_{bname}",
                    weights_dir=None,
                    drafter_dir=None,
                    specpilot_tree=None,
                    specpilot_venv=None,
                    use_pin=False,
                    mock_8xh100=True,
                    mock_gpus=None,
                    allow_greedy_only=False,
                )
                for cmd in plan["docker_commands"]:
                    self.assertEqual(cmd.count("--schedule-policy"), 1, f"{bname}: {cmd}")
                    self.assertEqual(cmd[cmd.index("--schedule-policy") + 1], "hrrn", bname)
                    self.assertFalse(any(a.startswith("--schedule-policy=") for a in cmd), cmd)

            # Reject --schedule-policy on vLLM builds (CLI & load_and_validate_build).
            for vllm_build in ("v1-current", "v1-rollback"):
                p_v = _run_repro(
                    ["--build", vllm_build, "--schedule-policy", "hrrn", "--dry-run", "--mock-8xh100"]
                )
                self.assertNotEqual(p_v.returncode, 0, vllm_build)
                self.assertIn("--schedule-policy", p_v.stderr)
                with self.assertRaisesRegex(ValueError, "--schedule-policy"):
                    repro.load_and_validate_build(
                        REPRO_DIR / "best_build.json",
                        vllm_build,
                        schedule_policy_override="hrrn",
                    )

            # Reject invalid --schedule-policy values (empty, whitespace, leading dash, shell meta, non-str/bool).
            for bad_cli in ("", "   ", "-hrrn", "--foo", "hrrn;rm", "hrrn/x"):
                p_bad = _run_repro(
                    [
                        "--build",
                        "v1-specpilot-dflash2",
                        f"--schedule-policy={bad_cli}",
                        "--dry-run",
                        "--mock-8xh100",
                    ]
                )
                self.assertNotEqual(p_bad.returncode, 0, bad_cli)
                self.assertIn("--schedule-policy", p_bad.stderr)

            for bad_val in ("", "   ", "-hrrn", "--foo", "hrrn;rm", True, False, 123):
                m_bad = Path(td) / f"manifest_bad_sp_{type(bad_val).__name__}_{abs(hash(str(bad_val)))}.json"
                m_bad_data = json.loads(json.dumps(manifest))
                m_bad_data["builds"]["v1-specpilot-dflash2"]["schedule_policy"] = bad_val
                m_bad.write_text(json.dumps(m_bad_data), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "--schedule-policy"):
                    repro.load_and_validate_build(m_bad, "v1-specpilot-dflash2")

        # 3. --router-work-open-weight validation & emission (including explicit 0 override vs router default 500).
        for bname, extra in (
            ("v1-current", []),
            ("v1-specpilot-tp2-dflash2", ["--allow-candidate"]),
        ):
            for wow in (0, 500, 1200):
                p_w = _run_repro(
                    [
                        "--build",
                        bname,
                        *extra,
                        "--router-work-open-weight",
                        str(wow),
                        "--dry-run",
                        "--mock-8xh100",
                    ]
                )
                self.assertEqual(p_w.returncode, 0, f"{bname} wow={wow}: {p_w.stderr}")
                rcmd = json.loads(p_w.stdout)["router_command"]
                self.assertIn("--work-open-weight", rcmd, f"{bname} wow={wow}")
                self.assertEqual(rcmd[rcmd.index("--work-open-weight") + 1], str(wow))

        with tempfile.TemporaryDirectory() as td:
            for label, val, expect_str in (
                ("zero", 0, "0"),
                ("750", 750, "750"),
                ("absent", "__DELETE__", None),
                ("none", None, None),
            ):
                m_w = Path(td) / f"manifest_wow_{label}.json"
                m_w_data = json.loads(json.dumps(manifest))
                if val == "__DELETE__":
                    m_w_data["builds"]["v1-current"]["router"].pop("work_open_weight", None)
                else:
                    m_w_data["builds"]["v1-current"]["router"]["work_open_weight"] = val
                m_w.write_text(json.dumps(m_w_data), encoding="utf-8")
                _, w_spec = repro.load_and_validate_build(m_w, "v1-current")
                w_cmd = repro.build_router_cmd(w_spec, ["http://127.0.0.1:8100"])
                if expect_str is None:
                    self.assertNotIn("--work-open-weight", w_cmd, label)
                else:
                    self.assertIn("--work-open-weight", w_cmd, label)
                    self.assertEqual(w_cmd[w_cmd.index("--work-open-weight") + 1], expect_str, label)

            for bad_cli in ("-1", "abc"):
                p_bad = _run_repro(
                    [
                        "--build",
                        "v1-current",
                        f"--router-work-open-weight={bad_cli}",
                        "--dry-run",
                        "--mock-8xh100",
                    ]
                )
                self.assertNotEqual(p_bad.returncode, 0, bad_cli)
                if bad_cli == "-1":
                    self.assertIn("work_open_weight", p_bad.stderr)

            _, base_spec = repro.load_and_validate_build(REPRO_DIR / "best_build.json", "v1-current")
            for bad in (-1, True, False, 500.5, "500"):
                m_bad = Path(td) / f"manifest_bad_wow_{type(bad).__name__}_{bad}.json"
                m_bad_data = json.loads(json.dumps(manifest))
                m_bad_data["builds"]["v1-current"]["router"]["work_open_weight"] = bad
                m_bad.write_text(json.dumps(m_bad_data), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "work_open_weight"):
                    repro.load_and_validate_build(m_bad, "v1-current")
                with self.assertRaisesRegex(ValueError, "work_open_weight"):
                    repro.load_and_validate_build(
                        REPRO_DIR / "best_build.json",
                        "v1-current",
                        router_work_open_weight_override=bad,  # type: ignore[arg-type]
                    )
                bad_spec = json.loads(json.dumps(base_spec))
                bad_spec["router"]["work_open_weight"] = bad
                with self.assertRaisesRegex(ValueError, "work_open_weight"):
                    repro.build_router_cmd(bad_spec, ["http://127.0.0.1:8100"])

        # 4. Full stacked-build one-command dry-run parity (FP8 KV + hrrn + least-homes-work).
        p_stack = _run_repro(
            [
                "--build",
                "v1-specpilot-tp2-dflash2",
                "--allow-candidate",
                "--enable-radix",
                "--max-mamba-cache-size",
                "128",
                "--max-total-tokens",
                "2097152",
                "--kv-cache-dtype",
                "fp8_e4m3",
                "--env",
                "SPECPILOT_PACKED_FP8_KV=1",
                "--env",
                "IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD=-1",
                "--schedule-policy",
                "hrrn",
                "--router-policy",
                "least-homes-work",
                "--router-work-open-weight",
                "500",
                "--router-home-ttl-s",
                "180",
                "--router-max-open-per-replica",
                "0",
                "--dry-run",
                "--mock-8xh100",
            ]
        )
        self.assertEqual(p_stack.returncode, 0, p_stack.stderr)
        stack_plan = json.loads(p_stack.stdout)
        self.assertEqual(stack_plan["layout"], "4x2")
        self.assertEqual(len(stack_plan["docker_commands"]), 4)
        for dcmd in stack_plan["docker_commands"]:
            for flag, expected in (
                ("--schedule-policy", "hrrn"),
                ("--kv-cache-dtype", "fp8_e4m3"),
                ("--max-total-tokens", "2097152"),
                ("--max-mamba-cache-size", "128"),
                ("--mamba-radix-cache-strategy", "extra_buffer_lazy"),
                ("--linear-attn-decode-backend", "triton"),
                ("--linear-attn-prefill-backend", "flashinfer"),
                ("--mamba-max-states-per-path", "-1"),
            ):
                self.assertIn(flag, dcmd)
                self.assertEqual(dcmd[dcmd.index(flag) + 1], expected)
            self.assertIn("--skip-server-warmup", dcmd)
            self.assertIn("SPECPILOT_PACKED_FP8_KV=1", dcmd)
            self.assertIn("IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD=-1", dcmd)
        rcmd_stack = stack_plan["router_command"]
        self.assertEqual(rcmd_stack[rcmd_stack.index("--policy") + 1], "least-homes-work")
        self.assertEqual(rcmd_stack[rcmd_stack.index("--work-open-weight") + 1], "500")
        self.assertEqual(rcmd_stack[rcmd_stack.index("--home-ttl-s") + 1], "180")
        self.assertNotIn("--max-open-per-replica", rcmd_stack)

        # 5. run_verification preserves work_open_weight=0, 750, and None (absent).
        _, v_spec = repro.load_and_validate_build(REPRO_DIR / "best_build.json", "v1-current", copies_override=1)
        for payload_wow, exp_wow in ((0, 0), (750, 750), (None, None)):
            stats_payload: dict[str, Any] = {
                "truncated_streams": 0,
                "replicas": [
                    {"ready": True, "picks_by_score": 4, "picks_by_rotation": 4, "stalls": 0, "homes": 1}
                ],
            }
            if payload_wow is not None:
                stats_payload["work_open_weight"] = payload_wow
            with tempfile.TemporaryDirectory() as td:
                wd = Path(td)
                (wd / "logs").mkdir()
                mname = str(v_spec["served_model_name"])

                def _fake_get(url: str, timeout_s: float = 10.0, payload: dict[str, Any] = stats_payload) -> tuple[int, str]:
                    if url.endswith("/metrics"):
                        return 200, "vllm:num_requests_finished 10\n"
                    if url.endswith("/v1/models"):
                        return 200, json.dumps({"data": [{"id": mname}]})
                    if url.endswith("/router/stats"):
                        return 200, json.dumps(payload)
                    raise AssertionError(f"unexpected GET {url}")

                def _fake_post(_url: str, _payload: dict[str, Any], timeout_s: float = 120.0) -> tuple[int, dict[str, Any]]:
                    return 200, {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

                def _fake_sse(_url: str, _payload: dict[str, Any], timeout_s: float = 120.0) -> dict[str, Any]:
                    return {"ok": True, "chunks": 2, "finish_reason": "stop", "saw_done": True, "error": None}

                with (
                    mock.patch.object(repro, "http_get_text", side_effect=_fake_get),
                    mock.patch.object(repro, "http_post_json", side_effect=_fake_post),
                    mock.patch.object(repro, "http_post_sse", side_effect=_fake_sse),
                    mock.patch.object(
                        repro.check_copies,
                        "check",
                        return_value={"ok": True, "copies_live": 1, "copies_expected": 1},
                    ),
                ):
                    ver = repro.run_verification(
                        v_spec,
                        router_url="http://127.0.0.1:18000",
                        replica_urls=["http://127.0.0.1:18100"],
                        workdir=wd,
                    )
                self.assertTrue(ver["ok"], ver)
                self.assertEqual(ver["router_stats"]["work_open_weight"], exp_wow)

        # 6. End-to-end --mock-clean-box proves --router-work-open-weight (0 and 750) reaches live router.py.
        for live_wow in (0, 750):
            with tempfile.TemporaryDirectory() as td:
                _, _, p_mock = _run_repro_with_port_retry(
                    lambda base_port, wd, w=live_wow: [
                        "--build",
                        "v1-current",
                        "--copies",
                        "2",
                        "--router-policy",
                        "least-homes-work",
                        "--router-work-open-weight",
                        str(w),
                        "--port",
                        str(base_port),
                        "--base-port",
                        str(base_port + 1),
                        "--workdir",
                        str(wd),
                        "--mock-clean-box",
                    ],
                    port_count=4,
                    workdir_root=Path(td),
                )
                self.assertEqual(p_mock.returncode, 0, f"wow={live_wow} stderr:\n{p_mock.stderr}\nstdout:\n{p_mock.stdout}")
                receipt = json.loads(p_mock.stdout)
                self.assertTrue(receipt["ok"], receipt)
                rstats = receipt["verification"]["router_stats"]
                self.assertEqual(rstats["policy"], "least-homes-work")
                self.assertEqual(rstats["work_open_weight"], live_wow)

        # 7. docs/launcher.md documents least-homes-work, --router-work-open-weight, and --schedule-policy.
        readme_text = (REPRO_DIR / "docs/launcher.md").read_text(encoding="utf-8")
        self.assertIn("least-homes-work", readme_text)
        self.assertIn("--router-work-open-weight", readme_text)
        self.assertIn("--schedule-policy", readme_text)

    def test_router_home_ttl_600_stale_keep16_and_strict_stats(self) -> None:
        """Verify 600s default home TTL, >=16-block deep stale prefix keep, strict stats validation, and docs."""
        import importlib

        sys.path.insert(0, str(REPRO_DIR / "runtime"))
        try:
            router_mod = importlib.import_module("router")
        finally:
            if sys.path and sys.path[0] == str(REPRO_DIR / "runtime"):
                sys.path.pop(0)

        self.assertEqual(router_mod.DEFAULT_HOME_TTL_S, 600.0)
        self.assertEqual(router_mod.DEFAULT_STALE_KEEP_BLOCKS, 16)

        # 1. CLI help advertises default 600 for --router-home-ttl-s.
        p_help = _run_repro(["--help"])
        self.assertEqual(p_help.returncode, 0, p_help.stderr)
        self.assertIn("default 600 on 4x2 TP=2 builds", p_help.stdout)

        # 2. Deep stale prefix keep boundary (score 15 spills, score 16 stays sticky, hard balance cap still wins)
        #    for both least-homes and least-homes-work.
        def _make_prompt(tag: str, n_blocks: int, block: int = 64) -> str:
            return "".join(f"{tag}-{i:04d}-".ljust(block, "x") for i in range(n_blocks))

        for policy in ("least-homes", "least-homes-work"):
            # (a) score == 15 (< 16) with home skew (> low_homes + 1) spills cold & drops stale home_key on r0.
            now = [100.0]
            rt = router_mod.Router(
                ["http://127.0.0.1:8100", "http://127.0.0.1:8102"],
                policy=policy,
                balance=12,
                block=64,
                min_match=2,
                home_ttl_s=600.0,
                home_idle_reset_s=5.0,
                clock=lambda: now[0],
            )
            for rep in rt.reps:
                rep.ready = True
            p15 = _make_prompt("s15h", 15)
            k15 = router_mod.block_keys(p15, 64)
            self.assertEqual(len(k15), 15)
            rt.reps[0].remember(k15)
            for j in range(3):
                rt.reps[0].remember_home(f"other-h-{j}", now[0])
            picked, _, _, _ = rt.pick_with_work({"prompt": p15})
            self.assertIs(picked, rt.reps[1], f"{policy}: score=15 home-skew stale hit must spill")
            self.assertEqual(rt.reps[0].by_score, 0, policy)
            if policy == "least-homes":
                self.assertEqual(rt.reps[1].by_rotation, 1, policy)
            else:
                self.assertEqual(rt.reps[1].by_work, 1, policy)
            self.assertNotIn(k15[1], rt.reps[0].blocks, policy)

            # (b) score == 15 (< 16) with open skew (> low_open + 1, <= balance) spills cold & drops stale home_key.
            rt_o = router_mod.Router(
                ["http://127.0.0.1:8100", "http://127.0.0.1:8102"],
                policy=policy,
                balance=12,
                block=64,
                min_match=2,
                home_ttl_s=600.0,
                home_idle_reset_s=5.0,
                clock=lambda: now[0],
            )
            for rep in rt_o.reps:
                rep.ready = True
            p15o = _make_prompt("s15o", 15)
            k15o = router_mod.block_keys(p15o, 64)
            rt_o.reps[0].remember(k15o)
            rt_o.reps[0].open = 3
            rt_o.reps[1].open = 0
            picked_o, _, _, _ = rt_o.pick_with_work({"prompt": p15o})
            self.assertIs(picked_o, rt_o.reps[1], f"{policy}: score=15 open-skew stale hit must spill")
            self.assertEqual(rt_o.reps[0].by_score, 0, policy)
            self.assertNotIn(k15o[1], rt_o.reps[0].blocks, policy)

            # (c) score == 16 (>= 16) with BOTH home skew (4 vs 0) and open skew (3 vs 0, <= balance=12) stays sticky.
            rt_k = router_mod.Router(
                ["http://127.0.0.1:8100", "http://127.0.0.1:8102"],
                policy=policy,
                balance=12,
                block=64,
                min_match=2,
                home_ttl_s=600.0,
                home_idle_reset_s=5.0,
                clock=lambda: now[0],
            )
            for rep in rt_k.reps:
                rep.ready = True
            p16 = _make_prompt("s16k", 16)
            k16 = router_mod.block_keys(p16, 64)
            self.assertEqual(len(k16), 16)
            rt_k.reps[0].remember(k16)
            for j in range(4):
                rt_k.reps[0].remember_home(f"other-k-{j}", now[0])
            rt_k.reps[0].open = 3
            rt_k.reps[1].open = 0
            picked_k, _, _, _ = rt_k.pick_with_work({"prompt": p16})
            self.assertIs(picked_k, rt_k.reps[0], f"{policy}: score=16 stale hit within balance must stay sticky")
            self.assertEqual(rt_k.reps[0].by_score, 1, policy)
            self.assertIn(k16[1], rt_k.reps[0].homes, policy)

            # (d) score == 16 STILL respects hard balance cap (open > low_open + balance -> spills to r1).
            rt_b = router_mod.Router(
                ["http://127.0.0.1:8100", "http://127.0.0.1:8102"],
                policy=policy,
                balance=2,
                block=64,
                min_match=2,
                home_ttl_s=600.0,
                home_idle_reset_s=5.0,
                clock=lambda: now[0],
            )
            for rep in rt_b.reps:
                rep.ready = True
            p16b = _make_prompt("s16b", 16)
            k16b = router_mod.block_keys(p16b, 64)
            rt_b.reps[0].remember(k16b)
            rt_b.reps[0].open = 3
            rt_b.reps[1].open = 0
            picked_b, _, _, _ = rt_b.pick_with_work({"prompt": p16b})
            self.assertIs(picked_b, rt_b.reps[1], f"{policy}: hard balance cap must override score=16 stale keep")

        # 3. run_verification rejects malformed work_open_weight values in /router/stats (fail-closed).
        _, v_spec = repro.load_and_validate_build(REPRO_DIR / "best_build.json", "v1-current", copies_override=1)
        mname = str(v_spec["served_model_name"])
        for bad_wow in (True, False, 1.5, -1, "500"):
            bad_payload: dict[str, Any] = {
                "truncated_streams": 0,
                "work_open_weight": bad_wow,
                "replicas": [
                    {"ready": True, "picks_by_score": 4, "picks_by_rotation": 4, "stalls": 0, "homes": 1}
                ],
            }
            with tempfile.TemporaryDirectory() as td:
                wd = Path(td)
                (wd / "logs").mkdir()

                def _fake_get_bad(url: str, timeout_s: float = 10.0, payload: dict[str, Any] = bad_payload) -> tuple[int, str]:
                    if url.endswith("/metrics"):
                        return 200, "vllm:num_requests_finished 10\n"
                    if url.endswith("/v1/models"):
                        return 200, json.dumps({"data": [{"id": mname}]})
                    if url.endswith("/router/stats"):
                        return 200, json.dumps(payload)
                    raise AssertionError(f"unexpected GET {url}")

                def _fake_post_bad(_url: str, _payload: dict[str, Any], timeout_s: float = 120.0) -> tuple[int, dict[str, Any]]:
                    return 200, {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

                def _fake_sse_bad(_url: str, _payload: dict[str, Any], timeout_s: float = 120.0) -> dict[str, Any]:
                    return {"ok": True, "chunks": 2, "finish_reason": "stop", "saw_done": True, "error": None}

                with (
                    mock.patch.object(repro, "http_get_text", side_effect=_fake_get_bad),
                    mock.patch.object(repro, "http_post_json", side_effect=_fake_post_bad),
                    mock.patch.object(repro, "http_post_sse", side_effect=_fake_sse_bad),
                    mock.patch.object(
                        repro.check_copies,
                        "check",
                        return_value={"ok": True, "copies_live": 1, "copies_expected": 1},
                    ),
                ):
                    with self.assertRaisesRegex(RuntimeError, "work_open_weight"):
                        repro.run_verification(
                            v_spec,
                            router_url="http://127.0.0.1:18000",
                            replica_urls=["http://127.0.0.1:18100"],
                            workdir=wd,
                        )

        # 4. docs/launcher.md documents 600s home TTL default, >=16-block deep stale keep, and stock-fallback omission of --schedule-policy.
        readme_text = (REPRO_DIR / "docs/launcher.md").read_text(encoding="utf-8")
        self.assertIn("--router-home-ttl-s", readme_text)
        self.assertIn("default `600`s", readme_text)
        self.assertIn("`>= 16` blocks", readme_text)
        self.assertIn("intentionally omits SpecPilot/SGLang-only `--schedule-policy`", readme_text)

    def test_client_api_key_auth_max_total_zero_and_language_model_only(self) -> None:
        """Vendored router@4f745b01990c CLIENT_API_KEY auth, --max-total-tokens 0 auto-size, and --language-model-only."""
        import urllib.error
        import urllib.request

        # 1. Vendored router.py matches VENDORED.json and advertises --client-api-key-env.
        vendored = json.loads((REPRO_DIR / "runtime" / "VENDORED.json").read_text(encoding="utf-8"))
        router_meta = vendored["files"]["router.py"]
        self.assertEqual(
            router_meta["sha256"],
            "4f745b01990c4e8810fbbca5fa85062a320c2aa1c338319487cbc14de2a61c99",
        )
        self.assertEqual(router_meta["bytes"], 157798)
        p_rhelp = subprocess.run(
            [sys.executable, "-B", str(REPRO_DIR / "runtime" / "router.py"), "--help"],
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        self.assertEqual(p_rhelp.returncode, 0, p_rhelp.stderr)
        self.assertIn("--client-api-key-env", p_rhelp.stdout)

        # 2. Non-loopback fail-closed guard, loopback exemptions, custom env var, and secret redaction.
        with tempfile.TemporaryDirectory() as td:
            clean = _clean_env(Path(td))

            for lo_host in ("127.0.0.1", "localhost", "[::1]"):
                p_lo = _run_repro(
                    ["--build", "v1-current", "--router-host", lo_host, "--dry-run", "--mock-8xh100"],
                    env=clean,
                )
                self.assertEqual(p_lo.returncode, 0, f"{lo_host}: {p_lo.stderr}")
                lo_plan = json.loads(p_lo.stdout)
                self.assertEqual(lo_plan["client_api_key_env"], "CLIENT_API_KEY")
                self.assertFalse(lo_plan["client_auth_configured"])
                rcmd = lo_plan["router_command"]
                self.assertIn("--client-api-key-env", rcmd)
                self.assertEqual(rcmd[rcmd.index("--client-api-key-env") + 1], "CLIENT_API_KEY")

            for remote_host in ("0.0.0.0", "10.0.0.5", "[::]"):
                p_rem_fail = _run_repro(
                    ["--build", "v1-current", "--router-host", remote_host, "--dry-run", "--mock-8xh100"],
                    env=clean,
                )
                self.assertNotEqual(p_rem_fail.returncode, 0, f"{remote_host} must fail closed without auth")
                self.assertIn("CLIENT_API_KEY", p_rem_fail.stderr)
                self.assertIn("--allow-unauthenticated-remote", p_rem_fail.stderr)

            # Whitespace-only CLIENT_API_KEY still fails closed on non-loopback.
            env_ws = dict(clean, CLIENT_API_KEY="   ")
            p_ws = _run_repro(
                ["--build", "v1-current", "--router-host", "0.0.0.0", "--dry-run", "--mock-8xh100"],
                env=env_ws,
            )
            self.assertNotEqual(p_ws.returncode, 0)

            # Valid CLIENT_API_KEY allows non-loopback and never echoes the credential value.
            tok_default = "-".join(("unit", "auth", "val", "42"))
            env_def = dict(clean, CLIENT_API_KEY=tok_default)
            p_def_auth = _run_repro(
                ["--build", "v1-current", "--router-host", "0.0.0.0", "--dry-run", "--mock-8xh100"],
                env=env_def,
            )
            self.assertEqual(p_def_auth.returncode, 0, p_def_auth.stderr)
            def_auth_plan = json.loads(p_def_auth.stdout)
            self.assertTrue(def_auth_plan["client_auth_configured"])
            self.assertEqual(def_auth_plan["client_api_key_env"], "CLIENT_API_KEY")
            self.assertNotIn(tok_default, p_def_auth.stdout)
            self.assertNotIn(tok_default, p_def_auth.stderr)

            # Custom --client-api-key-env name propagates to router_command and fails closed if unset.
            p_cust_fail = _run_repro(
                [
                    "--build",
                    "v1-current",
                    "--router-host",
                    "0.0.0.0",
                    "--client-api-key-env",
                    "MY_ROUTER_KEY",
                    "--dry-run",
                    "--mock-8xh100",
                ],
                env=env_def,
            )
            self.assertNotEqual(p_cust_fail.returncode, 0)
            self.assertIn("MY_ROUTER_KEY", p_cust_fail.stderr)

            tok_custom = "-".join(("custom", "router", "val", "99"))
            env_cust = dict(clean, MY_ROUTER_KEY=tok_custom)
            p_cust_ok = _run_repro(
                [
                    "--build",
                    "v1-current",
                    "--router-host",
                    "0.0.0.0",
                    "--client-api-key-env",
                    "MY_ROUTER_KEY",
                    "--dry-run",
                    "--mock-8xh100",
                ],
                env=env_cust,
            )
            self.assertEqual(p_cust_ok.returncode, 0, p_cust_ok.stderr)
            cust_plan = json.loads(p_cust_ok.stdout)
            self.assertTrue(cust_plan["client_auth_configured"])
            self.assertEqual(cust_plan["client_api_key_env"], "MY_ROUTER_KEY")
            rcmd_c = cust_plan["router_command"]
            self.assertEqual(rcmd_c[rcmd_c.index("--client-api-key-env") + 1], "MY_ROUTER_KEY")
            self.assertNotIn(tok_custom, p_cust_ok.stdout)
            self.assertNotIn(tok_custom, p_cust_ok.stderr)

            for bad_env in ("", "bad-name", "123BAD", "A B", " KEY"):
                p_bad_env = _run_repro(
                    [
                        "--build",
                        "v1-current",
                        "--client-api-key-env",
                        bad_env,
                        "--dry-run",
                        "--mock-8xh100",
                    ],
                    env=clean,
                )
                self.assertNotEqual(p_bad_env.returncode, 0, f"bad env {bad_env!r} must fail")
                self.assertIn("--client-api-key-env", p_bad_env.stderr)

        # 3. End-to-end mock clean-box rehearsal with real vendored router.py and custom auth env var.
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            tok_e2e = "-".join(("repro", "e2e", "val", "xyz"))
            e2e_env = dict(_clean_env(td_path / "home"), MY_ROUTER_KEY=tok_e2e)
            _, wd, p_e2e = _run_repro_with_port_retry(
                lambda base_port, wdir: [
                    "--build",
                    "v1-current",
                    "--copies",
                    "2",
                    "--client-api-key-env",
                    "MY_ROUTER_KEY",
                    "--port",
                    str(base_port),
                    "--base-port",
                    str(base_port + 1),
                    "--workdir",
                    str(wdir),
                    "--mock-clean-box",
                ],
                port_count=3,
                workdir_root=td_path / "runs",
                env=e2e_env,
            )
            self.assertEqual(p_e2e.returncode, 0, f"stdout={p_e2e.stdout}\nstderr={p_e2e.stderr}")
            receipt_text = (wd / "repro_receipt.json").read_text(encoding="utf-8")
            receipt = json.loads(receipt_text)
            self.assertTrue(receipt["ok"])
            self.assertTrue(receipt["client_auth_configured"])
            self.assertEqual(receipt["client_api_key_env"], "MY_ROUTER_KEY")
            rstats = receipt["verification"]["router_stats"]
            self.assertTrue(rstats["client_auth_configured"])
            self.assertEqual(rstats["client_api_key_env"], "MY_ROUTER_KEY")
            self.assertNotIn(tok_e2e, p_e2e.stdout)
            self.assertNotIn(tok_e2e, p_e2e.stderr)
            self.assertNotIn(tok_e2e, receipt_text)
            rlog_text = (wd / "logs" / "router.log").read_text(encoding="utf-8", errors="replace")
            self.assertNotIn(tok_e2e, rlog_text)

        # 4. Direct HTTP check against live vendored router.py: 401 without/wrong auth header, 200 with valid header, 200 /ready unauth.
        tok_live = "-".join(("live", "router", "val", "77"))
        tok_wrong = "-".join(("wrong", "val", "00"))
        auth_scheme = "Bearer"
        router_port = _find_contiguous_free_ports(2)
        dummy_backend_port = router_port + 1

        backend_auth_seen: list[str | None] = []

        class _QuietMockBackend(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/health":
                    self.send_response(200)
                    self.end_headers()
                    return
                if self.path == "/v1/models":
                    backend_auth_seen.append(self.headers.get("Authorization"))
                    body = json.dumps({"data": [{"id": "Qwen/Qwen3.8-27B-FP8"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

        backend_srv = socketserver.ThreadingTCPServer(("127.0.0.1", dummy_backend_port), _QuietMockBackend)
        backend_srv.daemon_threads = True
        backend_thr = threading.Thread(target=backend_srv.serve_forever, daemon=True)
        backend_thr.start()
        rproc: subprocess.Popen[str] | None = None
        try:
            with tempfile.TemporaryDirectory() as td:
                r_env = dict(_clean_env(Path(td)), CLIENT_API_KEY=tok_live)
                rproc = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        str(REPRO_DIR / "runtime" / "router.py"),
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(router_port),
                        "--replicas",
                        f"http://127.0.0.1:{dummy_backend_port}",
                        "--ready-path",
                        "/health",
                        "--client-api-key-env",
                        "CLIENT_API_KEY",
                    ],
                    env=r_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                ready_url = f"http://127.0.0.1:{router_port}/ready"
                deadline = time.monotonic() + 15.0
                ready_ok = False
                while time.monotonic() < deadline:
                    try:
                        with urllib.request.urlopen(ready_url, timeout=1.0) as resp:
                            if resp.status == 200:
                                ready_ok = True
                                break
                    except Exception:
                        time.sleep(0.1)
                self.assertTrue(ready_ok, "vendored router.py failed to become /ready")

                for protected in ("/v1/models", "/router/stats"):
                    url = f"http://127.0.0.1:{router_port}{protected}"
                    with self.assertRaises(urllib.error.HTTPError) as ctx_noauth:
                        urllib.request.urlopen(url, timeout=5.0)
                    self.assertEqual(ctx_noauth.exception.code, 401)
                    self.assertIn(auth_scheme, str(ctx_noauth.exception.headers.get("WWW-Authenticate", "")))

                    req_bad = urllib.request.Request(url, headers={"Authorization": f"{auth_scheme} {tok_wrong}"})
                    with self.assertRaises(urllib.error.HTTPError) as ctx_bad:
                        urllib.request.urlopen(req_bad, timeout=5.0)
                    self.assertEqual(ctx_bad.exception.code, 401)

                    req_ok = urllib.request.Request(url, headers={"Authorization": f"{auth_scheme} {tok_live}"})
                    with urllib.request.urlopen(req_ok, timeout=5.0) as resp_ok:
                        self.assertEqual(resp_ok.status, 200)
                self.assertEqual(backend_auth_seen, [None], "router must strip client Authorization before relay")
        finally:
            if rproc is not None:
                rproc.terminate()
                try:
                    rproc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    rproc.kill()
                    rproc.wait(timeout=5.0)
                if rproc.stdout:
                    rproc.stdout.close()
                if rproc.stderr:
                    rproc.stderr.close()
            backend_srv.shutdown()
            backend_srv.server_close()

        # 5. run_verification spy: auth header sent on router endpoints and NEVER leaked to replica /metrics.
        _, v_spec = repro.load_and_validate_build(REPRO_DIR / "best_build.json", "v1-current", copies_override=1)
        mname = str(v_spec["served_model_name"])
        seen_calls: list[tuple[str, str, dict[str, str] | None]] = []

        def _spy_get(url: str, timeout_s: float = 10.0, headers: dict[str, str] | None = None) -> tuple[int, str]:
            seen_calls.append(("GET", url, dict(headers) if headers is not None else None))
            if url.endswith("/metrics"):
                return 200, "vllm:num_requests_finished 10\n"
            if url.endswith("/v1/models"):
                return 200, json.dumps({"data": [{"id": mname}]})
            if url.endswith("/router/stats"):
                return 200, json.dumps(
                    {
                        "truncated_streams": 0,
                        "replicas": [
                            {"ready": True, "picks_by_score": 4, "picks_by_rotation": 4, "stalls": 0, "homes": 1}
                        ],
                    }
                )
            raise AssertionError(f"unexpected GET {url}")

        def _spy_post(
            url: str, payload: dict[str, Any], timeout_s: float = 120.0, headers: dict[str, str] | None = None
        ) -> tuple[int, dict[str, Any]]:
            seen_calls.append(("POST", url, dict(headers) if headers is not None else None))
            return 200, {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

        def _spy_sse(
            url: str, payload: dict[str, Any], timeout_s: float = 120.0, headers: dict[str, str] | None = None
        ) -> dict[str, Any]:
            seen_calls.append(("SSE", url, dict(headers) if headers is not None else None))
            return {"ok": True, "chunks": 2, "finish_reason": "stop", "saw_done": True, "error": None}

        tok_spy = "-".join(("spy", "val", "11"))
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)
            (wd / "logs").mkdir()
            with (
                mock.patch.dict(os.environ, {"CLIENT_API_KEY": tok_spy}, clear=False),
                mock.patch.object(repro, "http_get_text", side_effect=_spy_get),
                mock.patch.object(repro, "http_post_json", side_effect=_spy_post),
                mock.patch.object(repro, "http_post_sse", side_effect=_spy_sse),
                mock.patch.object(
                    repro.check_copies,
                    "check",
                    return_value={"ok": True, "copies_live": 1, "copies_expected": 1},
                ),
            ):
                ver = repro.run_verification(
                    v_spec,
                    router_url="http://127.0.0.1:18000",
                    replica_urls=["http://127.0.0.1:18100"],
                    workdir=wd,
                )
        self.assertTrue(ver["router_stats"]["client_auth_configured"])
        self.assertEqual(ver["router_stats"]["client_api_key_env"], "CLIENT_API_KEY")
        expected_hdr = {"Authorization": f"{auth_scheme} {tok_spy}"}
        metrics_calls = [hdr for method, url, hdr in seen_calls if method == "GET" and url.endswith("/metrics")]
        router_calls = [
            (method, url, hdr)
            for method, url, hdr in seen_calls
            if not (method == "GET" and url.endswith("/metrics"))
        ]
        self.assertGreaterEqual(len(metrics_calls), 2)
        for hdr in metrics_calls:
            self.assertIsNone(hdr, "Bearer token must NEVER be sent to replica /metrics")
        self.assertGreaterEqual(len(router_calls), 5)
        for method, url, hdr in router_calls:
            self.assertEqual(hdr, expected_hdr, f"missing Bearer auth on {method} {url}")

        # 6. --max-total-tokens 0 auto-sizes KV (clears manifest default + extra_engine_args); bounds and engine gate enforced.
        with tempfile.TemporaryDirectory() as td:
            clean = _clean_env(Path(td))
            p_mtt_def = _run_repro(
                [
                    "--build",
                    "v1-specpilot-tp2-dflash2",
                    "--allow-candidate",
                    "--tp",
                    "4",
                    "--dry-run",
                    "--mock-8xh100",
                ],
                env=clean,
            )
            self.assertEqual(p_mtt_def.returncode, 0, p_mtt_def.stderr)
            mtt_def_plan = json.loads(p_mtt_def.stdout)
            self.assertEqual(mtt_def_plan["max_total_tokens"], 1048576)
            self.assertIn("--max-total-tokens", mtt_def_plan["docker_commands"][0])

            p_mtt_zero = _run_repro(
                [
                    "--build",
                    "v1-specpilot-tp2-dflash2",
                    "--allow-candidate",
                    "--tp",
                    "4",
                    "--max-total-tokens",
                    "0",
                    "--dry-run",
                    "--mock-8xh100",
                ],
                env=clean,
            )
            self.assertEqual(p_mtt_zero.returncode, 0, p_mtt_zero.stderr)
            mtt_zero_plan = json.loads(p_mtt_zero.stdout)
            self.assertIsNone(mtt_zero_plan["max_total_tokens"])
            self.assertNotIn("--max-total-tokens", mtt_zero_plan["docker_commands"][0])

            # Invalid bounds (-1, 1, 127) and vllm build fail closed.
            for bad_mtt in ("-1", "1", "127"):
                p_bad_mtt = _run_repro(
                    [
                        "--build",
                        "v1-specpilot-tp2-dflash2",
                        "--allow-candidate",
                        "--max-total-tokens",
                        bad_mtt,
                        "--dry-run",
                        "--mock-8xh100",
                    ],
                    env=clean,
                )
                self.assertNotEqual(p_bad_mtt.returncode, 0, f"--max-total-tokens {bad_mtt} must fail")
                self.assertIn(">= 128", p_bad_mtt.stderr)

            p_vllm_mtt0 = _run_repro(
                ["--build", "v1-current", "--max-total-tokens", "0", "--dry-run", "--mock-8xh100"],
                env=clean,
            )
            self.assertNotEqual(p_vllm_mtt0.returncode, 0)
            self.assertIn("specpilot/sglang", p_vllm_mtt0.stderr)

        for bool_mtt in (True, False):
            with self.assertRaisesRegex(ValueError, ">= 128"):
                repro.load_and_validate_build(
                    REPRO_DIR / "best_build.json",
                    "v1-specpilot-tp2-dflash2",
                    allow_candidate=True,
                    max_total_tokens_override=bool_mtt,  # type: ignore[arg-type]
                )

        # Strip --max-total-tokens from extra_engine_args when override=0 and dedup when positive.
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "manifest.json"
            mraw = json.loads((REPRO_DIR / "best_build.json").read_text(encoding="utf-8"))
            mraw["builds"]["v1-specpilot-tp2-dflash2"]["extra_engine_args"] = [
                "--max-total-tokens",
                "999999",
                "--language-model-only",
            ]
            mraw["builds"]["v1-specpilot-tp2-dflash2"]["speculative_extra_args"] = list(
                mraw["builds"]["v1-specpilot-tp2-dflash2"].get("speculative_extra_args") or []
            ) + ["--language-model-only"]
            mpath.write_text(json.dumps(mraw), encoding="utf-8")
            _, sp0 = repro.load_and_validate_build(
                mpath,
                "v1-specpilot-tp2-dflash2",
                allow_candidate=True,
                max_total_tokens_override=0,
                language_model_only_override=True,
            )
            self.assertIsNone(sp0["max_total_tokens"])
            srv_plan = {"cuda_visible_devices": "0,1", "port": 30000}
            cmd0 = repro.build_engine_container_cmd(
                sp0,
                srv_plan,
                replica_idx=0,
                container_name="test-r0",
                weights_host_dir=Path(td),
                drafter_host_dir=Path(td),
                use_pin=False,
            )
            self.assertNotIn("--max-total-tokens", cmd0)
            self.assertEqual(cmd0.count("--language-model-only"), 1)

            _, sp_pos = repro.load_and_validate_build(
                mpath,
                "v1-specpilot-tp2-dflash2",
                allow_candidate=True,
                max_total_tokens_override=524288,
            )
            cmd_pos = repro.build_engine_container_cmd(
                sp_pos,
                srv_plan,
                replica_idx=0,
                container_name="test-r0",
                weights_host_dir=Path(td),
                drafter_host_dir=Path(td),
                use_pin=False,
            )
            self.assertEqual(cmd_pos.count("--max-total-tokens"), 1)
            self.assertEqual(cmd_pos[cmd_pos.index("--max-total-tokens") + 1], "524288")

            # Manifest-level max_total_tokens=0 (without CLI override) also strips extra_engine_args / speculative_extra_args.
            mraw_z = json.loads((REPRO_DIR / "best_build.json").read_text(encoding="utf-8"))
            mraw_z["builds"]["v1-specpilot-tp2-dflash2"]["max_total_tokens"] = 0
            mraw_z["builds"]["v1-specpilot-tp2-dflash2"]["extra_engine_args"] = ["--max-total-tokens", "777777"]
            mraw_z["builds"]["v1-specpilot-tp2-dflash2"]["speculative_extra_args"] = list(
                mraw_z["builds"]["v1-specpilot-tp2-dflash2"].get("speculative_extra_args") or []
            ) + ["--max-total-tokens", "888888"]
            mpath_z = Path(td) / "manifest_zero.json"
            mpath_z.write_text(json.dumps(mraw_z), encoding="utf-8")
            _, sp_mz = repro.load_and_validate_build(mpath_z, "v1-specpilot-tp2-dflash2", allow_candidate=True)
            self.assertIsNone(sp_mz["max_total_tokens"])
            cmd_mz = repro.build_engine_container_cmd(
                sp_mz,
                srv_plan,
                replica_idx=0,
                container_name="test-r0",
                weights_host_dir=Path(td),
                drafter_host_dir=Path(td),
                use_pin=False,
            )
            self.assertNotIn("--max-total-tokens", cmd_mz)

        # 7. --language-model-only across specpilot, sglang, vllm, stock-fallback propagation, and non-bool rejection.
        with tempfile.TemporaryDirectory() as td:
            clean = _clean_env(Path(td))
            for bname, extra_cli in (
                ("v1-current", []),
                ("v1-sglang100-candidate", ["--allow-candidate"]),
                ("v1-specpilot-tp2-dflash2", ["--allow-candidate", "--tp", "4"]),
            ):
                p_lmo = _run_repro(
                    ["--build", bname, *extra_cli, "--language-model-only", "--dry-run", "--mock-8xh100"],
                    env=clean,
                )
                self.assertEqual(p_lmo.returncode, 0, f"{bname}: {p_lmo.stderr}")
                lmo_plan = json.loads(p_lmo.stdout)
                self.assertTrue(lmo_plan["language_model_only"])
                self.assertEqual(lmo_plan["docker_commands"][0].count("--language-model-only"), 1)

            # Propagates to stock fallback replica command too.
            p_fb_lmo = _run_repro(
                [
                    "--build",
                    "v1-specpilot-tp2-dflash2",
                    "--allow-candidate",
                    "--tp",
                    "4",
                    "--stock-fallback-replicas",
                    "1",
                    "--language-model-only",
                    "--dry-run",
                    "--mock-8xh100",
                ],
                env=clean,
            )
            self.assertEqual(p_fb_lmo.returncode, 0, p_fb_lmo.stderr)
            fb_lmo_plan = json.loads(p_fb_lmo.stdout)
            self.assertEqual(len(fb_lmo_plan["docker_commands"]), 2)
            for cmd in fb_lmo_plan["docker_commands"]:
                self.assertEqual(cmd.count("--language-model-only"), 1)

            # Non-bool language_model_only in manifest fails closed.
            bad_mpath = Path(td) / "bad_lmo.json"
            bad_raw = json.loads((REPRO_DIR / "best_build.json").read_text(encoding="utf-8"))
            bad_raw["builds"]["v1-current"]["language_model_only"] = "yes"
            bad_mpath.write_text(json.dumps(bad_raw), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "language_model_only"):
                repro.load_and_validate_build(bad_mpath, "v1-current")

        # 8. docs/launcher.md documents CLIENT_API_KEY auth, --max-total-tokens 0, and --language-model-only.
        readme_text = (REPRO_DIR / "docs/launcher.md").read_text(encoding="utf-8")
        self.assertIn("CLIENT_API_KEY", readme_text)
        self.assertIn("--client-api-key-env", readme_text)
        self.assertIn("--allow-unauthenticated-remote", readme_text)
        self.assertIn("--max-total-tokens", readme_text)
        self.assertIn("--language-model-only", readme_text)

    def test_u140_fp8kv_target_overlay_mounts_shas_and_index(self) -> None:
        """v1-sp-4x2-fp8kv-u140 boots the kvcal overlay: pinned SHAs, /models/target-src + overlay mounts."""
        import hashlib

        manifest = json.loads((REPRO_DIR / "best_build.json").read_text(encoding="utf-8"))
        b = manifest["builds"]["v1-sp-4x2-fp8kv-u140"]
        self.assertEqual(b["kv_cache_dtype"], "fp8_e4m3")
        self.assertEqual(b["engine_env"]["SPECPILOT_PACKED_FP8_KV"], "1")
        self.assertEqual(b["engine_env"]["SPECPILOT_D8R3_RBLOCK"], "mr56")
        self.assertEqual(
            b["target_overlay"],
            {
                "files": {
                    "kv_scales.safetensors": "33393a0134748ea5b6b751c65cc11105019eceb835e4fbc7ca0c4904005e4fa5",
                    "model.safetensors.index.json": "97d225e55fe38f2f2d023926c06d36793447dd52f4b3c8b4f203588134dfbe51",
                }
            },
        )
        self.assertNotIn("s3://", json.dumps(b))

        base_args = ["--build", "v1-sp-4x2-fp8kv-u140", "--allow-candidate", "--dry-run", "--mock-8xh100"]
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # 1. Without --target-overlay-dir the overlay build is refused.
            p = _run_repro(base_args + ["--workdir", str(tdp / "w0")])
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("pass --target-overlay-dir", p.stderr)

            # 2. --target-overlay-dir on a build without target_overlay is refused.
            p = _run_repro(["--build", "v1-specpilot-dflash2", "--dry-run", "--mock-8xh100", "--target-overlay-dir", str(tdp)])
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("pins no target_overlay", p.stderr)

            # 3. Dry-run with the flag: model path is the overlay, snapshot mounted at /models/target-src.
            wd = tdp / "w1"
            p = _run_repro(base_args + ["--workdir", str(wd), "--target-overlay-dir", str(tdp)])
            self.assertEqual(p.returncode, 0, p.stderr)
            cmd0 = json.loads(p.stdout)["docker_commands"][0]
            self.assertEqual(cmd0[cmd0.index("--model-path") + 1], "/models/target")
            vols = [cmd0[i + 1] for i, x in enumerate(cmd0) if x == "-v"]
            self.assertTrue(any(v.endswith("models--Qwen--Qwen3.8-27B-FP8:/models/target-src:ro") for v in vols), vols)
            ovl_vols = [v for v in vols if v.endswith(":/models/target:ro")]
            self.assertEqual(len(ovl_vols), 1, vols)
            self.assertIn("/weights/target-overlay-", ovl_vols[0])

            # 4. build_target_overlay: copies pinned files, links the rest to container paths, checks SHAs/index.
            repo = tdp / "hub" / "models--Qwen--Qwen3.8-27B-FP8"
            snap = repo / "snapshots" / "rev1"
            (repo / "blobs").mkdir(parents=True)
            snap.mkdir(parents=True)
            base_map = {"model.layers.0.mlp.w": "layers-0.safetensors"}
            (snap / "config.json").write_text("{}", encoding="utf-8")
            (snap / "layers-0.safetensors").write_bytes(b"w0")
            (snap / "model.safetensors.index.json").write_text(json.dumps({"weight_map": base_map}), encoding="utf-8")
            src = tdp / "ovl"
            src.mkdir()
            kv = b"kvscales"
            (src / "kv_scales.safetensors").write_bytes(kv)

            def _write_index(extra: dict[str, str]) -> str:
                raw = json.dumps({"weight_map": {**base_map, **extra}}).encode("utf-8")
                (src / "model.safetensors.index.json").write_bytes(raw)
                return hashlib.sha256(raw).hexdigest()

            idx_sha = _write_index({"model.layers.3.self_attn.k_scale": "kv_scales.safetensors"})
            spec = {
                "engine": "specpilot",
                "target_overlay": {
                    "files": {
                        "kv_scales.safetensors": hashlib.sha256(kv).hexdigest(),
                        "model.safetensors.index.json": idx_sha,
                    }
                },
            }
            out = repro.build_target_overlay(spec, snap, src, tdp / "wl")
            self.assertEqual((out / "kv_scales.safetensors").read_bytes(), kv)
            self.assertFalse((out / "kv_scales.safetensors").is_symlink())
            self.assertEqual(os.readlink(out / "config.json"), "/models/target-src/snapshots/rev1/config.json")
            self.assertEqual(
                os.readlink(out / "layers-0.safetensors"), "/models/target-src/snapshots/rev1/layers-0.safetensors"
            )
            self.assertEqual(sorted(x.name for x in out.iterdir()), sorted(
                ["config.json", "layers-0.safetensors", "model.safetensors.index.json", "kv_scales.safetensors"]
            ))
            # Idempotent rebuild.
            self.assertEqual(repro.build_target_overlay(spec, snap, src, tdp / "wl"), out)

            # SHA mismatch is refused.
            bad = json.loads(json.dumps(spec))
            bad["target_overlay"]["files"]["kv_scales.safetensors"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "sha256 mismatch for kv_scales.safetensors"):
                repro.build_target_overlay(bad, snap, src, tdp / "wl2")

            # Index that rewires a base weight or adds a key to an unpinned file is refused.
            for extra, msg in (
                ({"model.layers.0.mlp.w": "kv_scales.safetensors"}, "changes base weight_map"),
                ({"model.layers.3.self_attn.v_scale": "other.safetensors"}, "not a pinned overlay file"),
            ):
                bad2 = json.loads(json.dumps(spec))
                bad2["target_overlay"]["files"]["model.safetensors.index.json"] = _write_index(extra)
                with self.assertRaisesRegex(ValueError, msg):
                    repro.build_target_overlay(bad2, snap, src, tdp / "wl3")

            # 5. Manifest validation rejects path-like names, bad SHAs, and non-specpilot engines.
            for ov, msg in (
                ({"files": {"../x": "a" * 64}}, "invalid target_overlay file name"),
                ({"files": {"x.bin": "A" * 64}}, "64 lowercase hex"),
                ({"files": {}}, "non-empty"),
                ({"files": {"x.bin": "a" * 64}, "src": "s"}, "exactly one key"),
            ):
                with self.assertRaisesRegex(ValueError, msg):
                    repro._validate_target_overlay({"target_overlay": ov}, "specpilot")
            with self.assertRaisesRegex(ValueError, "only supported with specpilot"):
                repro._validate_target_overlay({"target_overlay": {"files": {"x.bin": "a" * 64}}}, "vllm")


if __name__ == "__main__":
    unittest.main()
