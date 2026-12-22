#!/usr/bin/env python3
"""Dynamic GPU/NUMA/CPU core pinning planner for 8xH100 hosts and any subset.

Reads real host topology from nvidia-smi + sysfs (or saved setup.sh files / mock fixtures on CPU)
and computes strictly disjoint CPU sets + NUMA memory bindings for:
  - OS / offload reserve (NUMA node 0)
  - Router (dedicated cores on NUMA node 0, disjoint from all engines)
  - Benchmark client (dedicated cores on NUMA node 1 when >=2 NUMA nodes, else node 0)
  - Each engine replica (equal slice of local-NUMA physical cores, keeping HT siblings together)

Outputs both Docker flags (--cpuset-cpus, --cpuset-mems, --gpus) and bare-metal numactl flags
(--physcpubind, --membind) plus capped OMP_NUM_THREADS, and verifies zero overlap invariants.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def parse_cpulist(spec: str) -> list[int]:
    """Parse Linux cpulist like '0-47,96-143' into a sorted unique list of ints."""
    out: set[int] = set()
    spec = (spec or "").strip()
    if not spec or spec.upper() == "N/A":
        return []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"inverted CPU range: {part!r}")
            out.update(range(lo, hi + 1))
        else:
            out.add(int(part))
    return sorted(out)


def format_cpulist(cpus: list[int]) -> str:
    """Format sorted ints into compact Linux cpulist syntax like '0-7,96-103'."""
    if not cpus:
        return ""
    s = sorted(set(cpus))
    ranges: list[str] = []
    start = prev = s[0]
    for c in s[1:]:
        if c == prev + 1:
            prev = c
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = c
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def normalize_bdf(bdf: str) -> list[str]:
    """Return candidate sysfs PCI BDF strings for nvidia-smi bus IDs (8-hex or 4-hex domain)."""
    b = (bdf or "").strip().lower()
    if not b:
        return []
    cands = [b]
    parts = b.split(":")
    if len(parts) == 3 and len(parts[0]) == 8 and parts[0].startswith("0000"):
        cands.append(f"{parts[0][4:]}:{parts[1]}:{parts[2]}")
    return cands


def _read_text(p: Path) -> str | None:
    try:
        return p.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def read_numa_nodes(sysfs_root: Path, allowed_cpus: set[int] | None = None) -> dict[int, list[int]]:
    """Read online NUMA node -> CPU list from sysfs."""
    node_dir = sysfs_root / "sys/devices/system/node"
    nodes: dict[int, list[int]] = {}
    if node_dir.is_dir():
        for entry in sorted(node_dir.iterdir()):
            m = re.fullmatch(r"node(\d+)", entry.name)
            if not m:
                continue
            nid = int(m.group(1))
            txt = _read_text(entry / "cpulist")
            if not txt:
                continue
            cpus = parse_cpulist(txt)
            if allowed_cpus is not None:
                cpus = [c for c in cpus if c in allowed_cpus]
            if cpus:
                nodes[nid] = cpus
    if not nodes:
        if allowed_cpus:
            nodes[0] = sorted(allowed_cpus)
        else:
            nodes[0] = list(range(os.cpu_count() or 1))
    return dict(sorted(nodes.items()))


def read_core_groups(sysfs_root: Path, cpus: list[int]) -> list[list[int]]:
    """Group CPUs into physical cores using thread_siblings_list so HT siblings stay together."""
    cpu_set = set(cpus)
    seen: set[int] = set()
    groups: list[list[int]] = []
    for c in sorted(cpus):
        if c in seen:
            continue
        sib_txt = _read_text(sysfs_root / f"sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")
        if sib_txt:
            sibs = [x for x in parse_cpulist(sib_txt) if x in cpu_set]
        else:
            sibs = [c]
        if not sibs:
            sibs = [c]
        for x in sibs:
            seen.add(x)
        groups.append(sorted(sibs))
    return groups


def parse_nvidia_topo(text: str) -> dict[int, dict]:
    """Parse `nvidia-smi topo -m` for GPU -> {cpu_affinity, numa_affinity}."""
    clean = ANSI_RE.sub("", text or "")
    lines = [ln for ln in clean.splitlines() if ln.strip()]
    header_idx = -1
    headers: list[str] = []
    for i, ln in enumerate(lines):
        if "CPU Affinity" in ln or "NUMA Affinity" in ln:
            header_idx = i
            # Columns are tab-separated in nvidia-smi topo -m; fall back to 2+ spaces.
            cols = [c.strip() for c in ln.split("\t") if c.strip()]
            if len(cols) < 3:
                cols = [c.strip() for c in re.split(r"\s{2,}", ln.strip()) if c.strip()]
            headers = cols
            break
    if header_idx < 0:
        return {}
    cpu_col = next((i for i, h in enumerate(headers) if h.lower() == "cpu affinity"), None)
    numa_col = next((i for i, h in enumerate(headers) if h.lower() == "numa affinity"), None)
    out: dict[int, dict] = {}
    for ln in lines[header_idx + 1 :]:
        if ln.startswith("Legend:"):
            break
        parts = [c.strip() for c in ln.split("\t") if c.strip()]
        if len(parts) < 3:
            parts = [c.strip() for c in re.split(r"\s{2,}", ln.strip()) if c.strip()]
        if not parts:
            continue
        m = re.fullmatch(r"GPU(\d+)", parts[0])
        if not m:
            continue
        gid = int(m.group(1))
        # Header omits the row-label column in nvidia-smi topo -m, so data columns are shifted by +1.
        shift = 1 if len(parts) == len(headers) + 1 else 0
        info: dict = {}
        if cpu_col is not None and cpu_col + shift < len(parts):
            c_str = parts[cpu_col + shift]
            if c_str and c_str.upper() != "N/A":
                info["cpu_affinity"] = parse_cpulist(c_str)
        if numa_col is not None and numa_col + shift < len(parts):
            n_str = parts[numa_col + shift]
            if re.fullmatch(r"\d+", n_str):
                info["numa_affinity"] = int(n_str)
        out[gid] = info
    return out


def parse_gpu_csv(text: str) -> list[dict]:
    """Parse `nvidia-smi --query-gpu=index,pci.bus_id,uuid --format=csv,noheader`."""
    gpus: list[dict] = []
    for ln in (text or "").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        gpus.append({
            "index": int(parts[0]),
            "pci_bus_id": parts[1],
            "uuid": parts[2] if len(parts) >= 3 else f"GPU-mock-{parts[0]}",
        })
    return sorted(gpus, key=lambda g: g["index"])


def run_cmd_optional(cmd: list[str], timeout: float = 10.0) -> str | None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def mock_8xh100_topology() -> tuple[dict[int, list[int]], list[list[int]], list[dict], dict[int, dict]]:
    """Realistic 8xH100 host topology: 2 NUMA nodes, 96 physical cores (192 vCPUs), 8x H100 SXM5."""
    # Dual-socket 48c/96t host: node 0 = 0-47,96-143; node 1 = 48-95,144-191
    nodes = {
        0: list(range(0, 48)) + list(range(96, 144)),
        1: list(range(48, 96)) + list(range(144, 192)),
    }
    core_groups = [[c, c + 96] for c in range(96)]
    bdfs = [
        "00000000:53:00.0", "00000000:64:00.0", "00000000:75:00.0", "00000000:86:00.0",
        "00000000:97:00.0", "00000000:A8:00.0", "00000000:B9:00.0", "00000000:CA:00.0",
    ]
    gpus = [{"index": i, "pci_bus_id": bdfs[i], "uuid": f"GPU-mock-8xh100-{i:02d}"} for i in range(8)]
    topo = {
        i: {
            "numa_affinity": 0 if i < 4 else 1,
            "cpu_affinity": nodes[0 if i < 4 else 1],
        }
        for i in range(8)
    }
    return nodes, core_groups, gpus, topo


def discover_topology(
    *,
    sysfs_root: Path = Path("/"),
    topo_file: Path | None = None,
    gpu_csv_file: Path | None = None,
    mock_8xh100: bool = False,
    mock_gpus: int | None = None,
) -> dict:
    """Discover NUMA nodes, physical core groups, and GPU -> NUMA mapping."""
    if mock_8xh100:
        nodes, core_groups, gpus, topo = mock_8xh100_topology()
        gpu_records = []
        for g in gpus:
            gid = g["index"]
            gpu_records.append({
                **g,
                "numa_node": topo[gid]["numa_affinity"],
                "numa_source": "mock_8xh100",
            })
        return {"numa_nodes": nodes, "core_groups": core_groups, "gpus": gpu_records, "mode": "mock_8xh100"}

    allowed: set[int] | None = None
    if sysfs_root == Path("/"):
        try:
            allowed = set(os.sched_getaffinity(0))
        except AttributeError:
            allowed = None
    nodes = read_numa_nodes(sysfs_root, allowed_cpus=allowed)
    all_cpus = sorted(c for cs in nodes.values() for c in cs)
    core_groups = read_core_groups(sysfs_root, all_cpus)

    topo_text = _read_text(topo_file) if topo_file else (
        run_cmd_optional(["nvidia-smi", "topo", "-m"]) if mock_gpus is None else None
    )
    topo = parse_nvidia_topo(topo_text or "")

    csv_text = _read_text(gpu_csv_file) if gpu_csv_file else (
        run_cmd_optional(["nvidia-smi", "--query-gpu=index,pci.bus_id,uuid", "--format=csv,noheader"])
        if mock_gpus is None else None
    )
    gpus = parse_gpu_csv(csv_text or "")

    if not gpus and topo:
        gpus = [{"index": gid, "pci_bus_id": "", "uuid": f"GPU-topo-{gid}"} for gid in sorted(topo)]
    if not gpus:
        n_mock = mock_gpus if mock_gpus is not None else 8
        gpus = [{"index": i, "pci_bus_id": "", "uuid": f"GPU-mock-{i:02d}"} for i in range(n_mock)]

    node_ids = sorted(nodes.keys())
    gpu_records: list[dict] = []
    for pos, g in enumerate(gpus):
        gid = g["index"]
        numa_node: int | None = None
        numa_src = "fallback_even"

        # 1. sysfs PCI numa_node (most direct kernel source)
        for cand in normalize_bdf(g.get("pci_bus_id", "")):
            txt = _read_text(sysfs_root / f"sys/bus/pci/devices/{cand}/numa_node")
            if txt and re.fullmatch(r"-?\d+", txt):
                val = int(txt)
                if val in nodes:
                    numa_node = val
                    numa_src = "sysfs_pci"
                    break

        # 2. nvidia-smi topo -m NUMA Affinity column
        if numa_node is None and gid in topo:
            na = topo[gid].get("numa_affinity")
            if na is not None and na in nodes:
                numa_node = na
                numa_src = "nvidia_topo_numa"
            elif topo[gid].get("cpu_affinity"):
                aff = set(topo[gid]["cpu_affinity"])
                best_n = max(node_ids, key=lambda nid: len(aff & set(nodes[nid])))
                if len(aff & set(nodes[best_n])) > 0:
                    numa_node = best_n
                    numa_src = "nvidia_topo_cpu"

        # 3. Even fallback across online NUMA nodes
        if numa_node is None:
            numa_node = node_ids[(pos * len(node_ids)) // max(1, len(gpus))]
            numa_src = "fallback_even"

        gpu_records.append({**g, "numa_node": numa_node, "numa_source": numa_src})

    return {
        "numa_nodes": nodes,
        "core_groups": core_groups,
        "gpus": gpu_records,
        "mode": "live" if (mock_gpus is None and topo_file is None and gpu_csv_file is None) else "fixture",
    }


def parse_groups(layout: str | None, groups_arg: str | None, gpu_ids: list[int]) -> list[list[int]]:
    """Turn --groups or --layout + --gpus into a list of GPU-index lists, one per replica."""
    if groups_arg:
        groups = []
        for part in groups_arg.split(";"):
            part = part.strip()
            if not part:
                continue
            g = parse_cpulist(part)
            if not g:
                raise ValueError(f"empty GPU group in {groups_arg!r}")
            groups.append(g)
        if not groups:
            raise ValueError("no GPU groups parsed")
        return groups

    layout = (layout or f"{len(gpu_ids)}x1").strip().lower()
    m = re.fullmatch(r"(\d+)x(\d+)", layout)
    if not m:
        raise ValueError(f"invalid --layout {layout!r}; expected NxTP like 8x1, 4x1, 4x2, 2x2, 1x4, 1x8")
    n_srv, tp = int(m.group(1)), int(m.group(2))
    if n_srv <= 0 or tp <= 0:
        raise ValueError(f"invalid --layout {layout!r}")
    if len(gpu_ids) < n_srv * tp:
        raise ValueError(f"layout {layout} needs {n_srv * tp} GPUs, only {len(gpu_ids)} selected: {gpu_ids}")
    sel = gpu_ids[: n_srv * tp]
    return [sel[i * tp : (i + 1) * tp] for i in range(n_srv)]


def _take_cores(avail_groups: list[list[int]], want_vcpus: int) -> tuple[list[int], list[list[int]]]:
    """Pop whole physical core groups until at least want_vcpus are collected (leaving >=1 group if possible)."""
    taken: list[int] = []
    idx = 0
    while idx < len(avail_groups) and len(taken) < want_vcpus:
        taken.extend(avail_groups[idx])
        idx += 1
    return sorted(taken), avail_groups[idx:]


def build_pin_plan(
    topo: dict,
    *,
    layout: str | None = "8x1",
    gpus_spec: str | None = None,
    groups_arg: str | None = None,
    base_port: int = 8100,
    router_port: int = 8000,
    os_vcpus: int | None = None,
    router_vcpus: int | None = None,
    client_vcpus: int | None = None,
    max_omp_threads: int = 4,
    port_by_gpu: bool = True,
) -> dict:
    """Compute a complete, verified, disjoint CPU + NUMA pinning plan."""
    gpu_by_id = {g["index"]: g for g in topo["gpus"]}
    selected_gpus = parse_cpulist(gpus_spec) if gpus_spec else sorted(gpu_by_id.keys())
    for gid in selected_gpus:
        if gid not in gpu_by_id:
            raise ValueError(f"GPU {gid} not present in discovered GPUs {sorted(gpu_by_id.keys())}")
    groups = parse_groups(layout, groups_arg, selected_gpus)

    numa_nodes: dict[int, list[int]] = {int(k): list(v) for k, v in topo["numa_nodes"].items()}
    node_ids = sorted(numa_nodes.keys())
    total_vcpus = sum(len(v) for v in numa_nodes.values())

    # Organize physical core groups per NUMA node
    cg_by_node: dict[int, list[list[int]]] = {}
    for nid in node_ids:
        nset = set(numa_nodes[nid])
        cgs = [sorted(c for c in g if c in nset) for g in topo["core_groups"]]
        cg_by_node[nid] = [g for g in cgs if g]
        if not cg_by_node[nid]:
            cg_by_node[nid] = [[c] for c in sorted(numa_nodes[nid])]

    # Smart defaults: symmetric on dual-socket 8xH100 (192 vCPUs, 2 nodes -> 8 OS + 8 router on n0, 16 client on n1 -> 20/GPU)
    if os_vcpus is None:
        os_vcpus = 8 if total_vcpus >= 128 else (4 if total_vcpus >= 32 else 1)
    if router_vcpus is None:
        router_vcpus = 8 if total_vcpus >= 128 else (4 if total_vcpus >= 32 else 1)
    if client_vcpus is None:
        client_vcpus = 16 if total_vcpus >= 128 else (4 if total_vcpus >= 32 else 1)

    # Cap reserves so every server still gets at least 1 core group
    min_srv_groups = len(groups)
    total_groups = sum(len(v) for v in cg_by_node.values())
    if total_groups < min_srv_groups + 3:
        raise ValueError(f"not enough CPU core groups ({total_groups}) for {min_srv_groups} servers + OS/router/client")

    # Reserve OS and Router on node 0
    n0 = node_ids[0]
    os_cpus, cg_by_node[n0] = _take_cores(cg_by_node[n0], os_vcpus)
    router_cpus, cg_by_node[n0] = _take_cores(cg_by_node[n0], router_vcpus)

    # Reserve Client on node 1 if available (keeps GPU CPU budgets symmetric on 2-node 8-GPU hosts!), else node 0
    client_node = node_ids[1] if len(node_ids) >= 2 else n0
    client_cpus, cg_by_node[client_node] = _take_cores(cg_by_node[client_node], client_vcpus)

    # Group replicas by primary NUMA node (for cross-node TP like 1x8, span all involved nodes)
    replicas_by_node: dict[int, list[int]] = {nid: [] for nid in node_ids}
    replica_nodes: list[list[int]] = []
    for idx, grp in enumerate(groups):
        nids = sorted({gpu_by_id[gid]["numa_node"] for gid in grp})
        replica_nodes.append(nids)
        if len(nids) == 1:
            replicas_by_node[nids[0]].append(idx)
        else:
            # Multi-NUMA replica (e.g. TP8 spanning nodes 0 and 1): allocate slices on each node it spans
            for nid in nids:
                replicas_by_node[nid].append(idx)

    # Partition remaining core groups evenly per NUMA node across replicas assigned to that node
    replica_cpus: dict[int, list[int]] = {i: [] for i in range(len(groups))}
    replica_phys_cores: dict[int, int] = {i: 0 for i in range(len(groups))}
    for nid in node_ids:
        ridxs = replicas_by_node[nid]
        if not ridxs:
            continue
        pool = cg_by_node[nid]
        if len(pool) < len(ridxs):
            raise ValueError(
                f"NUMA node {nid} has only {len(pool)} remaining core groups for {len(ridxs)} replicas"
            )
        per = len(pool) // len(ridxs)
        rem = len(pool) % len(ridxs)
        cursor = 0
        for pos, ridx in enumerate(ridxs):
            cnt = per + (1 if pos < rem else 0)
            slice_groups = pool[cursor : cursor + cnt]
            cursor += cnt
            replica_phys_cores[ridx] += len(slice_groups)
            for g in slice_groups:
                replica_cpus[ridx].extend(g)

    servers = []
    for idx, grp in enumerate(groups):
        cpus = sorted(replica_cpus[idx])
        cpulist = format_cpulist(cpus)
        nids = replica_nodes[idx]
        membind = ",".join(str(n) for n in nids)
        port = base_port + (grp[0] if port_by_gpu else idx)
        if port == router_port:
            raise ValueError(f"server {idx} port {port} collides with router_port {router_port}")
        omp = min(max_omp_threads, max(1, replica_phys_cores[idx]))
        gpu_csv = ",".join(str(g) for g in grp)
        common_env = {
            "OMP_NUM_THREADS": str(omp),
            "OPENBLAS_NUM_THREADS": str(omp),
            "MKL_NUM_THREADS": str(omp),
            "TOKENIZERS_PARALLELISM": "false",
        }
        servers.append({
            "id": f"gpu{gpu_csv.replace(',', '_')}",
            "index": idx,
            "gpus": grp,
            "cuda_visible_devices": gpu_csv,
            "gpu_uuids": [gpu_by_id[g]["uuid"] for g in grp],
            "numa_nodes": nids,
            "numa_sources": sorted({gpu_by_id[g]["numa_source"] for g in grp}),
            "port": port,
            "url": f"http://127.0.0.1:{port}",
            "cpus": cpus,
            "cpuset": cpulist,
            "vcpu_count": len(cpus),
            "physical_cores": replica_phys_cores[idx],
            "omp_num_threads": omp,
            "numactl_prefix": ["numactl", f"--physcpubind={cpulist}", f"--membind={membind}"],
            "docker_pin_args": [
                f"--cpuset-cpus={cpulist}",
                f"--cpuset-mems={membind}",
                "--gpus",
                f'"device={gpu_csv}"' if "," in gpu_csv else f"device={gpu_csv}",
            ],
            "env": {
                "CUDA_VISIBLE_DEVICES": gpu_csv,
                **common_env,
            },
            # Inside `docker run --gpus device=<gpu_csv>`, NVIDIA runtime remaps passed GPU(s)
            # to container-local indices 0..TP-1; setting CUDA_VISIBLE_DEVICES=4 crashes CUDA.
            "docker_env": dict(common_env),
        })

    plan = {
        "schema": "qwen38.pin_plan.v1",
        "topology_mode": topo["mode"],
        "layout": layout or f"{len(groups)}x{len(groups[0])}",
        "total_vcpus": total_vcpus,
        "numa_nodes": {str(k): format_cpulist(v) for k, v in numa_nodes.items()},
        "os_reserve": {
            "numa_node": n0,
            "cpus": os_cpus,
            "cpuset": format_cpulist(os_cpus),
            "vcpu_count": len(os_cpus),
        },
        "router": {
            "port": router_port,
            "url": f"http://127.0.0.1:{router_port}",
            "numa_node": n0,
            "cpus": router_cpus,
            "cpuset": format_cpulist(router_cpus),
            "vcpu_count": len(router_cpus),
            "numactl_prefix": ["numactl", f"--physcpubind={format_cpulist(router_cpus)}", f"--membind={n0}"],
        },
        "client": {
            "numa_node": client_node,
            "cpus": client_cpus,
            "cpuset": format_cpulist(client_cpus),
            "vcpu_count": len(client_cpus),
            "numactl_prefix": ["numactl", f"--physcpubind={format_cpulist(client_cpus)}", f"--membind={client_node}"],
        },
        "servers": servers,
    }
    verify_plan(plan, numa_nodes)
    return plan


def verify_plan(plan: dict, numa_nodes: dict[int, list[int]]) -> None:
    """Assert every hard safety invariant: disjoint GPUs, disjoint CPUs, unique ports, local NUMA."""
    seen_gpus: set[int] = set()
    seen_ports: set[int] = {plan["router"]["port"]}
    buckets: list[tuple[str, set[int]]] = [
        ("os_reserve", set(plan["os_reserve"]["cpus"])),
        ("router", set(plan["router"]["cpus"])),
        ("client", set(plan["client"]["cpus"])),
    ]
    seen_uuids: set[str] = set()
    for s in plan["servers"]:
        if not s["gpus"]:
            raise AssertionError(f"server {s['id']} has no GPUs")
        for g in s["gpus"]:
            if g in seen_gpus:
                raise AssertionError(f"GPU {g} assigned to multiple servers")
            seen_gpus.add(g)
        for u in s.get("gpu_uuids", []):
            if u:
                if u in seen_uuids:
                    raise AssertionError(f"duplicate GPU UUID {u} across servers (BUG-1)")
                seen_uuids.add(u)
        if s["port"] in seen_ports:
            raise AssertionError(f"duplicate port {s['port']}")
        seen_ports.add(s["port"])
        scpus = set(s["cpus"])
        if not scpus:
            raise AssertionError(f"server {s['id']} has empty CPU set")
        allowed_node_cpus = set()
        for nid in s["numa_nodes"]:
            allowed_node_cpus.update(numa_nodes[nid])
        if not scpus.issubset(allowed_node_cpus):
            raise AssertionError(f"server {s['id']} CPUs {s['cpuset']} not subset of NUMA {s['numa_nodes']}")
        buckets.append((s["id"], scpus))

    seen_cpus: dict[int, str] = {}
    for name, cset in buckets:
        if not cset:
            raise AssertionError(f"bucket {name} has empty CPU set")
        for c in cset:
            if c in seen_cpus:
                raise AssertionError(f"CPU {c} overlaps between {seen_cpus[c]} and {name}")
            seen_cpus[c] = name


def format_summary(plan: dict) -> str:
    lines = [
        f"pin_plan ({plan['topology_mode']}): layout={plan['layout']} total_vcpus={plan['total_vcpus']} "
        f"numa={plan['numa_nodes']}",
        f"  os_reserve : numa={plan['os_reserve']['numa_node']} vcpus={plan['os_reserve']['vcpu_count']:2d} "
        f"cpuset={plan['os_reserve']['cpuset']}",
        f"  router     : numa={plan['router']['numa_node']} vcpus={plan['router']['vcpu_count']:2d} "
        f"port={plan['router']['port']} cpuset={plan['router']['cpuset']}",
        f"  client     : numa={plan['client']['numa_node']} vcpus={plan['client']['vcpu_count']:2d} "
        f"cpuset={plan['client']['cpuset']}",
    ]
    for s in plan["servers"]:
        lines.append(
            f"  {s['id']:10s} : port={s['port']} gpus={s['cuda_visible_devices']:7s} "
            f"numa={','.join(map(str, s['numa_nodes']))} vcpus={s['vcpu_count']:2d} "
            f"omp={s['omp_num_threads']} cpuset={s['cpuset']} src={','.join(s['numa_sources'])}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compute disjoint GPU/NUMA/CPU pinning plan for 8xH100")
    ap.add_argument("--layout", default="8x1", help="NxTP layout (e.g. 8x1, 4x1, 4x2, 2x2, 1x4, 1x8)")
    ap.add_argument("--gpus", default=None, help="GPU list/range to use (e.g. 0-7, 0-3, 4-7)")
    ap.add_argument("--groups", default=None, help="Explicit semicolon-separated GPU groups (e.g. 0,1;2,3)")
    ap.add_argument("--base-port", type=int, default=8100)
    ap.add_argument("--router-port", type=int, default=8000)
    ap.add_argument("--os-vcpus", type=int, default=None)
    ap.add_argument("--router-vcpus", type=int, default=None)
    ap.add_argument("--client-vcpus", type=int, default=None)
    ap.add_argument("--max-omp-threads", type=int, default=4)
    ap.add_argument("--sequential-ports", action="store_true", help="Assign base_port+idx instead of base_port+first_gpu")
    ap.add_argument("--sysfs-root", type=Path, default=Path("/"))
    ap.add_argument("--topo-file", type=Path, default=None, help="Saved `nvidia-smi topo -m` file")
    ap.add_argument("--gpu-csv", type=Path, default=None, help="Saved `nvidia-smi --query-gpu=index,pci.bus_id,uuid` csv")
    ap.add_argument("--mock-8xh100", action="store_true", help="Use realistic 192-vCPU 2-NUMA 8xH100 host topology")
    ap.add_argument("--mock-gpus", type=int, default=None, help="Synthesize N GPUs on local CPU host (CPU rehearsal)")
    ap.add_argument("--out", type=Path, default=None, help="Write JSON plan to this path")
    ap.add_argument("--json", action="store_true", help="Print JSON plan to stdout")
    a = ap.parse_args(argv)

    topo = discover_topology(
        sysfs_root=a.sysfs_root,
        topo_file=a.topo_file,
        gpu_csv_file=a.gpu_csv,
        mock_8xh100=a.mock_8xh100,
        mock_gpus=a.mock_gpus,
    )
    plan = build_pin_plan(
        topo,
        layout=a.layout,
        gpus_spec=a.gpus,
        groups_arg=a.groups,
        base_port=a.base_port,
        router_port=a.router_port,
        os_vcpus=a.os_vcpus,
        router_vcpus=a.router_vcpus,
        client_vcpus=a.client_vcpus,
        max_omp_threads=a.max_omp_threads,
        port_by_gpu=not a.sequential_ports,
    )
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    if a.json:
        print(json.dumps(plan, indent=2))
    else:
        print(format_summary(plan))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
