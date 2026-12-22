"""scale: how many servers a load needs, from the recipe's measured scaling block (package.json "scaling").

One rule everywhere (the single-host `autoscale` supervisor, the router's /router/stats `desired`, Helm's KEDA trigger and
install.sh's sizing): a server holds its cell's users (the concurrency the cell was measured at); the load is the
engines' own requests running + waiting, summed over the ready servers; desired servers = ceil(load / cell users),
clamped to [min, max]. Up at once (a server takes the measured warm/cold start time to be ready); down only after the
load has stayed low for down_after_s, one server at a time, drained first (no new requests, open ones finish).

A recipe without a measured scaling block gets a refusal, never a guessed rule.
"""
from __future__ import annotations

import copy
from fractions import Fraction
import math
import re
import sys
from pathlib import Path

REQUIRED = {"lb": ("servers", "x", "source"), "start_s": ("warm", "cold", "source")}
ROUTER_POLICIES = ("round-robin", "prefix", "prefix-work", "least-homes")
TOLERANCE = 0.1     # Kubernetes HPA's default: no change while load / (current x per server) is within 10% of 1
METRIC = "vllm:num_requests_running + vllm:num_requests_waiting"
_LB_POINT_RE = re.compile(r"\b(\d+) servers[^x;]{0,40}?x(\d+(?:\.\d+)?)", re.ASCII)


class Refused(Exception):
    pass


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_finite_float(v: object) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(float(v))
    except OverflowError:
        return False


def _is_finite_num(v: object) -> bool:
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return True
    return isinstance(v, float) and math.isfinite(v)


def _nonempty_str(v: object) -> bool:
    return isinstance(v, str) and bool(v.strip())


def check_block(s: dict | None) -> list[str]:
    """What a spec's scaling block lacks (empty = complete). Every number needs its measured source."""
    if s is None or (isinstance(s, dict) and not s):
        return ["no scaling block"]
    if not isinstance(s, dict):
        return ["scaling block must be a dict"]
    miss = []
    for k, fields in REQUIRED.items():
        sec = s.get(k)
        sec_d = sec if isinstance(sec, dict) else {}
        for f in fields:
            val = sec_d.get(f)
            if f == "source":
                if not _nonempty_str(val):
                    miss.append(f"{k}.{f}")
            elif val in (None, ""):
                miss.append(f"{k}.{f}")
    rp = s.get("router_policy")
    if rp is not None:
        if (not isinstance(rp, dict)
                or rp.get("policy") not in ROUTER_POLICIES
                or not _nonempty_str(rp.get("source"))):
            miss.append("router_policy.policy (round-robin|prefix|prefix-work|least-homes) + router_policy.source (the measured LB row)")
        else:
            for k in ("balance", "work_open_weight", "max_open", "max_open_per_replica"):
                v = rp.get(k)
                if v is not None and (not _is_int(v) or v < 0):
                    miss.append(f"router_policy.{k} (integer >= 0)")
            for k in ("block_chars", "min_match_blocks"):
                v = rp.get(k)
                if v is not None and (not _is_int(v) or v < 1):
                    miss.append(f"router_policy.{k} (integer >= 1)")
            for k in ("home_ttl_s", "home_idle_reset_s"):
                v = rp.get(k)
                if v is not None and (not _is_finite_float(v) or v < 0):
                    miss.append(f"router_policy.{k} (finite >= 0)")
    lb = s.get("lb") if isinstance(s.get("lb"), dict) else {}
    srv = lb.get("servers")
    if srv not in (None, "") and (not _is_int(srv) or srv < 2):
        miss.append("lb.servers >= 2 (one server measures no scaling)")
    x_val = lb.get("x")
    if x_val not in (None, "") and (not _is_finite_float(x_val) or x_val <= 0):
        miss.append("lb.x (finite > 0)")
    st = s.get("start_s") if isinstance(s.get("start_s"), dict) else {}
    for f in ("warm", "cold"):
        v = st.get(f)
        if v not in (None, "") and (not _is_finite_float(v) or v < 0):
            miss.append(f"start_s.{f} (finite >= 0)")
    for k in ("down_after_s", "drain_s"):
        v = s.get(k)
        if v is not None and (not _is_int(v) or v < 1):
            miss.append(f"{k} (integer >= 1)")
    up = s.get("up_after_s")
    if up is not None and (not _is_int(up) or up < 0):
        miss.append("up_after_s (integer >= 0)")
    poll = s.get("poll_s")
    if poll is not None and (not _is_finite_float(poll) or poll <= 0):
        miss.append("poll_s (finite > 0)")
    tol = s.get("tolerance")
    if tol is not None and (not _is_finite_float(tol) or tol < 0):
        miss.append("tolerance (finite >= 0)")
    return miss


def block(spec_scaling: dict | None) -> dict | None:
    """package.json "scaling" from spec.json's: the measured numbers plus the rule's constants; None without one."""
    if spec_scaling is None:
        return None
    miss = check_block(spec_scaling)
    if miss:
        raise SystemExit(f"spec scaling block incomplete ({', '.join(miss)}): measure it (servers behind the router, "
                         "warm and cold start) or drop the block; a recipe without measured scaling ships no autoscaling")
    s = spec_scaling
    down_s = s["down_after_s"] if s.get("down_after_s") is not None else 120
    drain_s = s["drain_s"] if s.get("drain_s") is not None else 120
    up_s = s["up_after_s"] if s.get("up_after_s") is not None else 20
    return {"metric": METRIC, "per_server": "the cell's users",
            "lb": copy.deepcopy(s["lb"]), "start_s": copy.deepcopy(s["start_s"]),
            "down_after_s": down_s, "drain_s": drain_s, "up_after_s": up_s,
            "poll_s": 2, "tolerance": TOLERANCE,
            **({"ramp": copy.deepcopy(s["ramp"])} if s.get("ramp") else {}),
            **({"router_policy": copy.deepcopy(s["router_policy"])} if s.get("router_policy") is not None else {})}


def lb_points(s: dict | None) -> dict[int, float]:
    """{servers: x} measured: lb.servers / lb.x, plus every 'N servers xY' its source names (e.g. '2 servers x1.97')."""
    if not isinstance(s, dict):
        return {}
    lb = s.get("lb")
    if not isinstance(lb, dict):
        return {}
    pts: dict[int, float] = {}
    src = lb.get("source")
    if isinstance(src, str):
        for n_s, x_s in _LB_POINT_RE.findall(src):
            try:
                n_i = int(n_s)
                x_f = float(x_s)
            except ValueError:
                continue
            if n_i >= 2 and math.isfinite(x_f) and x_f > 0:
                pts[n_i] = x_f
    srv, x_val = lb.get("servers"), lb.get("x")
    if _is_int(srv) and srv >= 2 and _is_finite_float(x_val) and x_val > 0:
        pts[srv] = float(x_val)
    return pts


def need(pkg: dict) -> dict:
    if not isinstance(pkg, dict):
        raise Refused("package must be a dict")
    name = pkg.get("name") if _nonempty_str(pkg.get("name")) else "this recipe"
    s = pkg.get("scaling")
    if not s:
        raise Refused(f"{name} has no measured scaling data: autoscaling and multi-server "
                      "sizing are refused (no guessed rule). Run one server per cell; ask us for a recipe version "
                      "with scaling measured")
    miss = check_block(s)
    if miss:
        raise Refused(f"{name} has an invalid scaling block ({', '.join(miss)}): autoscaling and multi-server "
                      "sizing are refused (no guessed rule)")
    return s


def per_server(c: dict) -> int:
    """Users one server holds at the cell's measured latency: the spec's measured per_server_users (a KV-limited
    launch, e.g. 19 at 16k for a 128-user cell spread over servers), else the cell's users split over its replicas
    (ceil(users / replicas.n)), else the cell's users (a cell measured on one server). NEVER the replica's
    --max-num-seqs: that is the engine's request cap (it may be vLLM's own default, e.g. 1024), not a load."""
    if not isinstance(c, dict):
        raise Refused("cell must be a dict")
    psu = c.get("per_server_users")
    if psu is not None:
        if not _is_int(psu) or psu < 1:
            raise Refused("cell per_server_users must be an integer >= 1")
        return psu
    rep = c.get("replicas")
    if rep is not None and not isinstance(rep, dict):
        raise Refused("cell replicas must be a dict")
    n = 1
    if rep is not None:
        n_val = rep.get("n")
        if n_val is not None:
            if not _is_int(n_val) or n_val < 1:
                raise Refused("cell replicas.n must be an integer >= 1")
            n = n_val
    u = c.get("users")
    if not _is_int(u) or u < 1:
        raise Refused("cell users must be an integer >= 1")
    return (u + n - 1) // n


def pick_cell(pkg: dict, users: int, context: int) -> dict:
    """The cell for X users at Y context: the smallest context that holds Y, then the most users per server (fewest
    servers), unless every user fits the smaller cell (its latency is lower)."""
    if not _is_int(users) or users < 1:
        raise Refused("users must be >= 1")
    if not _is_int(context) or context < 1:
        raise Refused("context must be >= 1")
    if not isinstance(pkg, dict):
        raise Refused("package must be a dict")
    cells = pkg.get("cells")
    if not isinstance(cells, (list, tuple)) or not cells:
        raise Refused("package has no measured cells")
    for c in cells:
        if not isinstance(c, dict):
            raise Refused("cell entry must be a dict")
        if not _is_int(c.get("context")) or c["context"] < 1:
            raise Refused("cell context must be an integer >= 1")
        if not _is_int(c.get("users")) or c["users"] < 1:
            raise Refused("cell users must be an integer >= 1")
    fit = [c for c in cells if c["context"] >= context]
    if not fit:
        top = max(c["context"] for c in cells)
        raise Refused(f"context {context} is above every cell (max {top}): this recipe was not measured there")
    ctx = min(c["context"] for c in fit)
    row = sorted((c for c in fit if c["context"] == ctx), key=lambda c: c["users"])
    small = next((c for c in row if users <= c["users"]), None)
    return small or row[-1]


def _doctor():
    """Runtime's doctor module (loaded lazily: build.py loads scale.py by path without runtime/ on sys.path)."""
    try:
        import doctor
        return doctor
    except ModuleNotFoundError as exc:
        if exc.name != "doctor":
            raise
    rt = str(Path(__file__).resolve().parent)
    added = rt not in sys.path
    if added:
        sys.path.insert(0, rt)
    try:
        import doctor
        return doctor
    finally:
        if added:
            try:
                sys.path.remove(rt)
            except ValueError:
                pass


def plan(pkg: dict, users: int, context: int, gpus: int | None = None) -> dict:
    """install.sh / Helm sizing: cell, servers at peak, autoscale bounds, and what is measured vs extrapolated."""
    c = pick_cell(pkg, users, context)
    if gpus is not None and not _is_int(gpus):
        raise Refused("gpus must be an integer")
    if not _nonempty_str(c.get("cell")):
        raise Refused("selected cell is missing a valid 'cell' name")
    per = per_server(c)
    servers = (users + per - 1) // per
    out = {"cell": c["cell"], "per_server_users": per, "context": c["context"], "users": users,
           "servers_peak": servers, "min": 1, "max": servers, "notes": []}
    is_cpu = False
    if gpus is not None:
        is_cpu = _doctor()._is_cpu(pkg)          # the one CPU test (doctor's), so the env backend counts here too
        if is_cpu:
            if gpus < 0:
                raise Refused("gpus must be >= 0")
        else:
            if gpus < 1:
                raise Refused("no GPU")
    if servers == 1:
        out["mode"] = "one"
        return out
    s = need(pkg)
    out["mode"] = "autoscale"
    if gpus is not None and not is_cpu and servers > gpus:
        out["max"] = gpus
        out["notes"].append(f"{users} users at {c['cell']} need {servers} servers; {gpus} "
                            f"{'GPU holds' if gpus == 1 else 'GPUs hold'} {gpus * per} users at the measured "
                            "latency (more users queue)")
        if gpus == 1:                      # a supervisor over one GPU adds nothing to a plain server
            out["mode"] = "one"
            return out
    m = s["lb"]["servers"]
    if out["max"] > m:
        out["notes"].append(f"scaling measured up to {m} servers (x{s['lb']['x']} at {m}); "
                            f"{out['max']} servers is beyond the measurement")
    return out


def desired(load: float, per_server: int, lo: int, hi: int, current: int | None = None) -> int:
    """ceil(load / per_server) in [lo, hi]; with `current`, no change inside the 10% band. Closed-loop users at exactly
    a server's capacity read 17 of 16 for an instant (the next request queued before the last one leaves the gauge):
    measured on 4x H100 2026-11-28, a second server started in the 16-user phase without the band."""
    if not _is_finite_num(load):
        raise ValueError("load must be a finite number")
    if not _is_int(per_server) or per_server < 1:
        raise ValueError("per_server must be an integer >= 1")
    if not _is_int(lo) or lo < 0:
        raise ValueError("lo must be an integer >= 0")
    if not _is_int(hi) or hi < 0:
        raise ValueError("hi must be an integer >= 0")
    if current is not None and (not _is_int(current) or current < 0):
        raise ValueError("current must be an integer >= 0 or None")
    load_pos = load if load > 0 else 0
    f_load = Fraction(load_pos) if isinstance(load_pos, int) else Fraction(str(load_pos))
    if current:
        cap = current * per_server
        if abs(f_load - cap) <= Fraction(str(TOLERANCE)) * cap:
            return min(hi, max(lo, current))
    need_n = math.ceil(f_load / per_server)
    return min(hi, max(lo, need_n))


LOAD_GAUGES = ("vllm:num_requests_running", "vllm:num_requests_waiting",      # vLLM / vLLM-CPU
               "sglang:num_running_reqs", "sglang:num_queue_reqs",           # SGLang (--enable-metrics)
               "llamacpp:requests_processing", "llamacpp:requests_deferred", # llama.cpp (--metrics)
               "ovms_requests_current", "ovms_current_requests",             # OpenVINO Model Server
               "ovms_requests_waiting", "ovms_waiting_requests",
               "ovms:requests_active", "ovms:requests_queued")
_LOAD_GAUGES_SET = frozenset(LOAD_GAUGES)
_GAUGE_ALIAS = {"ovms_current_requests": "ovms_requests_current",     # two OVMS releases name one gauge two ways:
                "ovms_waiting_requests": "ovms_requests_waiting"}     # count only the first name a page uses


def _split_metric_line(line: str) -> tuple[str, list[str]] | None:
    """Split one Prometheus/OpenMetrics sample line into (metric_name, tokens_after_name_or_labels)."""
    i, n = 0, len(line)
    while i < n and not line[i].isspace() and line[i] != "{":
        i += 1
    if i == 0:
        return None
    name = line[:i]
    j = i
    while j < n and line[j].isspace():
        j += 1
    if j < n and line[j] == "{":
        in_str = False
        esc = False
        k = j + 1
        while k < n:
            ch = line[k]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "}":
                    break
            k += 1
        rest = line[k + 1:]
        if not rest or not rest[0].isspace():
            return None
        return name, rest.split()
    return name, line[j:].split()


def parse_metrics(text: str) -> float | None:
    """running + waiting from a vLLM, SGLang, llama.cpp, or OVMS /metrics page (summed over label sets); None when absent."""
    if not isinstance(text, str):
        return None
    tot, seen = 0.0, False
    first_name: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parsed = _split_metric_line(line)
        if parsed is None:
            continue
        name, rest = parsed
        if name not in _LOAD_GAUGES_SET or not rest or "_" in rest[0] or not rest[0].isascii():
            continue
        try:
            val = float(rest[0])
        except ValueError:
            continue
        if val < 0:
            continue
        new_tot = tot + val
        if not math.isfinite(new_tot):
            continue
        key = _GAUGE_ALIAS.get(name, name)
        if first_name.setdefault(key, name) != name:
            continue
        tot = new_tot
        seen = True
    return tot if seen else None
