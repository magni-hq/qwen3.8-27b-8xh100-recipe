"""Shared by the in-image commands: the package description and the cache layout. Standard library only: this folder
is copied into the recipe image as /opt/recipe/rt and runs on the image's own python3."""
from __future__ import annotations

import json
import math
import os
import re
import stat
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = Path(os.environ.get("SERVE_PACKAGE") or HERE.parent / "package.json")


def package() -> dict:
    return json.loads(PACKAGE.read_text())


def cache_dir() -> Path:
    return Path(os.environ.get("SERVE_CACHE_DIR") or "/cache")


METRICS_KEY_FILE = "metrics.key"   # in the cache volume. NEVER ship, export, tar or upload it with the cache (a key
                                   # minted for one deployment must not travel): any cache copier excludes this name.


_KEY_MAX_BYTES = 4096
_MAX_UID = 0xFFFFFFFF


def _read_key(p: Path) -> str:
    try:
        st_l = os.lstat(p)
        if not stat.S_ISREG(st_l.st_mode):
            return ""
        with open(p, "rb") as f:
            st_f = os.fstat(f.fileno())
            if not stat.S_ISREG(st_f.st_mode) or (st_f.st_dev, st_f.st_ino) != (st_l.st_dev, st_l.st_ino):
                return ""
            data = f.read(_KEY_MAX_BYTES + 1)
    except OSError:
        return ""
    if len(data) > _KEY_MAX_BYTES:
        return ""
    try:
        text = data.decode("utf-8").strip()
    except UnicodeDecodeError:
        return ""
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text):
        return ""
    return text


def ensure_metrics_key(cache: Path, env=None, chown=None, geteuid=None) -> str:
    """The front's operator key for /metrics, so a profiler next to it reads the engine with no client step.
    An operator-set SERVE_METRICS_KEY is kept and NOTHING is
    written ('set'). Else a non-empty <cache>/metrics.key is REUSED (never rotated), or a key is minted:
    secrets.token_urlsafe(32) into a temp file (O_EXCL 0600, fsync, owned by the cache volume's owner or
    SERVE_METRICS_KEY_UID when root), then os.link to the final name (atomic; an existing file wins and is reused).
    An empty / unreadable existing file is replaced with os.replace. env always takes the key the FILE holds, so serve
    and a profiler agree. ANY OSError in the write path -> 'unwritten' (the key in this env only): serve never stops for
    the profiler's key. The key is never printed. Returns 'set' | 'reused' | 'minted' | 'replaced' | 'unwritten'."""
    import secrets
    env = os.environ if env is None else env
    if env.get("SERVE_METRICS_KEY"):
        return "set"
    env.pop("SERVE_METRICS_KEY_WRITE", None)     # why a mint was not written ('no-links' | 'not-writable'): no secret
    p = Path(cache) / METRICS_KEY_FILE
    k = _read_key(p)
    if k:
        env["SERVE_METRICS_KEY"] = k
        return "reused"
    key = secrets.token_urlsafe(32)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    how = "minted"
    try:
        Path(cache).mkdir(parents=True, exist_ok=True)
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            raw = key.encode()
            written = 0
            while written < len(raw):
                n = os.write(fd, raw[written:])
                if n <= 0:
                    raise OSError("short write")
                written += n
            os.fchmod(fd, 0o600)                 # whatever the umask
            os.fsync(fd)
            uid_raw = env.get("SERVE_METRICS_KEY_UID")
            if isinstance(uid_raw, str) and uid_raw.isascii() and uid_raw.isdigit():
                uid_val = int(uid_raw)
                uid = uid_val if uid_val <= _MAX_UID else os.stat(cache).st_uid
            else:
                uid = os.stat(cache).st_uid
            if (geteuid or os.geteuid)() == 0 and uid != 0:
                (chown or os.fchown)(fd, uid, -1)   # the volume owner (the host user) can read it; still 0600
        finally:
            os.close(fd)
        linked = False
        try:
            os.link(tmp, p)                      # atomic, and never over an existing file
            linked = True
        except FileExistsError:
            pass
        except OSError:                          # a volume without hard links (some FUSE / object-store mounts)
            env["SERVE_METRICS_KEY_WRITE"] = "no-links"
            raise
        if not linked:
            k2 = _read_key(p)
            if k2:                               # another minter won: use its key
                env["SERVE_METRICS_KEY"] = k2
                return "reused"
            os.replace(tmp, p)                   # an empty / unreadable leftover: replaced atomically
            how = "replaced"
    except OSError:
        env["SERVE_METRICS_KEY"] = key
        env.setdefault("SERVE_METRICS_KEY_WRITE", "not-writable")
        return "unwritten"
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
    k3 = _read_key(p)                            # env = what the file holds (a racing replace: the last one)
    env["SERVE_METRICS_KEY"] = k3 or key
    return how if k3 else "unwritten"


def cell(pkg: dict, name: str) -> dict:
    """A cell by its short name (c16-16k) or its directory name."""
    for c in pkg["cells"]:
        if name in (c["cell"], c["dir"]):
            return c
    have = " ".join(c["cell"] for c in pkg["cells"])
    raise SystemExit(f"no cell '{name}' in this package (have: {have})")


def weights_for(pkg: dict) -> list[dict]:
    """The pinned checkpoints the recipe's launch reads: the model, plus the drafter for a kit recipe."""
    out = [pkg["model"]]
    if pkg["launch"].get("kit"):
        out += pkg["kit"].get("weights") or []
    return out


# Usage statistics / telemetry OFF by default in everything the image starts. vLLM reports hardware, model architecture
# and engine settings to its stats server at every engine start unless one of its switches is exactly "1"; Hugging Face
# Hub libraries add telemetry on Hub calls unless disabled; Ray (an optional vLLM executor) reports usage unless "0".
# A client turns one back on only by setting that variable in their own environment: their value is kept.
TELEMETRY_OFF = (("VLLM_NO_USAGE_STATS", "1"), ("VLLM_DO_NOT_TRACK", "1"), ("DO_NOT_TRACK", "1"),
                 ("HF_HUB_DISABLE_TELEMETRY", "1"), ("RAY_USAGE_STATS_ENABLED", "0"))


def telemetry_off_env() -> dict:
    """The switches above, each at the client's own value when they set one, else OFF."""
    return {k: os.environ.get(k, v) for k, v in TELEMETRY_OFF}


def neuron_precompiled(cell_env: dict) -> bool:
    """A Neuron host whose cell names its precompiled cache (SERVE_DEVICE_BACKEND=neuron and the cell env sets
    VLLM_CACHE_ROOT): that dir is read as is, never moved."""
    return (os.environ.get("SERVE_DEVICE_BACKEND") or "").strip().lower() == "neuron" and bool(cell_env.get("VLLM_CACHE_ROOT"))


_MAX_NEURON_CORE = 1024


def _neuron_ids(v) -> str:
    """'0-3,8' -> '0,1,2,3,8'; None or blank -> ''; malformed or oversized raises ValueError."""
    if v is None:
        return ""
    if not isinstance(v, str):
        raise ValueError(f"invalid Neuron core spec: {v!r}")
    if not v.strip():
        return ""
    ids = []
    for part in v.split(","):
        item = part.strip()
        if "-" in item:
            a, _, b = item.partition("-")
            if not (a.isascii() and a.isdigit() and b.isascii() and b.isdigit()):
                raise ValueError(f"invalid Neuron core range: {part!r}")
            lo, hi = int(a), int(b)
            if lo > hi or hi > _MAX_NEURON_CORE:
                raise ValueError(f"invalid Neuron core range: {part!r}")
            ids.extend(range(lo, hi + 1))
        else:
            if not (item.isascii() and item.isdigit()):
                raise ValueError(f"invalid Neuron core id: {part!r}")
            val = int(item)
            if val > _MAX_NEURON_CORE:
                raise ValueError(f"invalid Neuron core id: {part!r}")
            ids.append(val)
    return ",".join(map(str, ids))


def neuron_child_env(env: dict, parent: dict) -> dict:
    """The engine's final Neuron device env, applied LAST (after the package's cell env): vLLM Neuron's multiprocess
    executor refuses NEURON_RT_VISIBLE_CORES and reads NEURON_VISIBLE_DEVICES, and a host
    without EFA needs NEURON_SKIP_EFA_AFFINITY=1. The cores, first found wins: the PARENT's grant (this process's own
    env: autoscale's per-server NEURON_VISIBLE_DEVICES, else a container's NEURON_RT_VISIBLE_CORES expanded), then the
    package's NEURON_VISIBLE_DEVICES, then a legacy package NEURON_RT_VISIBLE_CORES expanded. A package value never
    replaces a grant the host made; a malformed grant raises ValueError instead of falling through. NEURON_RT_VISIBLE_CORES
    never reaches the engine. Off a Neuron host (SERVE_DEVICE_BACKEND != neuron) env is returned unchanged."""
    if (parent.get("SERVE_DEVICE_BACKEND") or env.get("SERVE_DEVICE_BACKEND") or "").strip().lower() != "neuron":
        return env
    out = dict(env)
    out.pop("NEURON_RT_VISIBLE_CORES", None)
    cores = (
        _neuron_ids(parent.get("NEURON_VISIBLE_DEVICES"))
        or _neuron_ids(parent.get("NEURON_RT_VISIBLE_CORES"))
        or _neuron_ids(env.get("NEURON_VISIBLE_DEVICES"))
        or _neuron_ids(env.get("NEURON_RT_VISIBLE_CORES"))
    )
    if cores:
        out["NEURON_VISIBLE_DEVICES"] = cores
    out.setdefault("NEURON_SKIP_EFA_AFFINITY", "1")
    return out


# JIT caches beside FlashInfer's, each moved from the container's home / /tmp to the cache volume (env var, volume subdir).
# Measured on GLM-5.3-Flash 8x H100, vLLM 0.34 image 0372147e2b3d (2026-12-07): TileLang's
# kernel warmup is 196-207 s per boot when ~/.tilelang/cache is empty, <1 s of DeepGEMM when VLLM_CACHE_ROOT is kept
# (DeepGEMM's DG_JIT_CACHE_DIR defaults under it); triton kernels, inductor's FX/AOT graphs (/tmp/torchinductor_<user>,
# 182 MB for GLM), the CUDA driver's PTX JIT cache (~/.nv), FlashInfer's TRT-LLM DeepGEMM cubin cache
# (~/.tensorrt_llm/cache, TRTLLM_DG_CACHE_DIR), SGLang's DeepGEMM, C++/CUDA JIT, and CuTe AOT caches
# (SGLANG_DG_CACHE_DIR, SGLANG_JIT_CACHE_DIR, SGLANG_CUTE_AOT_CACHE_DIR), and Blackwell FA4 CuTe-DSL / MINFER FMHA
# caches (FLASH_ATTENTION_CUTE_DSL_CACHE_DIR, MINFER_FMHA_CACHE_DIR) are rebuilt the same way. SGLANG_CACHE_DIR
# is intentionally left unset so image-installed files under ~/.cache/sglang (such as kernels.lock) remain visible, and
# DG_JIT_CACHE_DIR is left unset so vLLM keeps its DeepGEMM cache under VLLM_CACHE_ROOT while SGLang derives it from
# SGLANG_DG_CACHE_DIR. Each library keys its entries by its own version / arch / source hash, so one volume serves
# several images and GPUs. A cell's own value wins.
JIT_CACHES = (("TILELANG_CACHE_DIR", "tilelang"), ("TRITON_CACHE_DIR", "triton"),
              ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("CUDA_CACHE_PATH", "nv"),
              ("TRTLLM_DG_CACHE_DIR", "tensorrt_llm"), ("SGLANG_DG_CACHE_DIR", "sglang_dg"),
              ("SGLANG_JIT_CACHE_DIR", "sglang_jit"), ("SGLANG_CUTE_AOT_CACHE_DIR", "sglang_cute_aot"),
              ("FLASH_ATTENTION_CUTE_DSL_CACHE_DIR", "fa_cute_dsl"), ("MINFER_FMHA_CACHE_DIR", "minfer_fmha"))


def engine_env(pkg: dict, c: dict | None = None) -> dict:
    """Where the engine keeps what it downloads or compiles: all of it on the cache volume, so a restart reuses it;
    plus the cell's own measured environment (its kit.json env, e.g. VLLM_ENGINE_READY_TIMEOUT_S)."""
    root = cache_dir()
    own = (c or {}).get("env") or {}
    env = {**own, "HF_HOME": str(root / "hf"), "VLLM_CACHE_ROOT": str(root / "vllm")}
    if neuron_precompiled(own):
        # a Neuron server on precompiled NEFFs: the cache dir path is part of the NEFF cache key, so the cell's own
        # (the compile farm's) dir is kept; moving it misses every NEFF and the engine recompiles them all at boot
        env["VLLM_CACHE_ROOT"] = own["VLLM_CACHE_ROOT"]
    # FlashInfer builds its JIT modules (cached_ops, generated sources) under FLASHINFER_WORKSPACE_BASE/.cache/flashinfer/
    # <version>/<arch>; its default is the container's home, lost at every restart, so each boot rebuilt them (~70-270 s
    # measured). On the cache volume the next boot reuses them; the version / arch subdirs keep images apart. A cell
    # that sets it in its own measured env keeps its value.
    env.setdefault("FLASHINFER_WORKSPACE_BASE", str(root / "flashinfer"))
    # The other JIT caches an engine writes default to the container's home or /tmp, lost at every restart (JIT_CACHES).
    for k, sub in JIT_CACHES:
        env.setdefault(k, str(root / sub))
    # FlashAttention CuTe-DSL persistent .o cache defaults to off ("0"); enable it onto the cache volume unless a cell opts out.
    env.setdefault("FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED", "1")
    # Keep compiled FX and AOT-autograd graphs in TORCHINDUCTOR_CACHE_DIR across restarts unless a cell opts out.
    env.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    env.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
    # Enable verified boot-acceleration hooks in hot scheduler (SOM/MMB overlap, MMB token cache,
    # single-DP handshake skip, MNNVL FABRIC skip without IMEX, safe fork worker launch, empty
    # FlashInfer autotune cache save, and widest-per-group CUDA graph warmup). Default ON in the
    # packaged runtime; a non-empty operator env overrides, else a cell's explicit value wins.
    op_fast = os.environ.get("SERVE_BOOT_FAST_CORE")
    if op_fast is not None and op_fast.strip():
        env["SERVE_BOOT_FAST_CORE"] = op_fast
    else:
        env.setdefault("SERVE_BOOT_FAST_CORE", "1")
    # Codegen emits relative VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR="flashinfer-autotune-cache" for standalone launch.sh
    # on sm100+ fp4/fp8/mxfp4 kits. In a container, a relative path writes outside the cache volume (lost on restart,
    # omitted from the seal, and fails on a read-only working dir). Drop relative values so vLLM uses
    # $VLLM_CACHE_ROOT/flashinfer_autotune_cache (persisted, sealed under vllm/, and isolated on cold lock contention);
    # explicit absolute paths are kept as set.
    fi_at = env.get("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR")
    if fi_at is not None and not Path(str(fi_at)).is_absolute():
        env.pop("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", None)
    kit_sha = (pkg.get("kit") or {}).get("sha256")
    if pkg["launch"].get("kit") and kit_sha:
        # a pkg built without kit.sha256 has no versioned ext dir:
        # leave TARAZED_EXT_DIR unset rather than raise
        env["TARAZED_EXT_DIR"] = str(root / "kit-ext" / kit_sha[:12])
    env.update(telemetry_off_env())      # after the cell's env: a package cannot turn them back on, only the client
    return env


# Engine admin routes: never reachable from a client, at the front (serve.py) or the router. vLLM's dev / admin routes,
# /collective_rpc (any suffix), and EVERY /admin/* engine route (plugins: e.g. /admin/hot_sched, whose
# own loopback check sees the front's or the router's 127.0.0.1 connection, so it cannot tell a client from an operator:
# an admin-route reach test, 2026-11-29).
ENGINE_ADMIN = frozenset({"/collective_rpc", "/reset_prefix_cache", "/reset_mm_cache", "/reset_encoder_cache", "/sleep",
                          "/wake_up", "/is_sleeping", "/server_info", "/scale_elastic_ep", "/is_scaling_elastic_ep",
                          "/start_profile", "/stop_profile", "/update_weights", "/init_weight_transfer_engine", "/pause",
                          "/resume", "/abort_requests", "/get_world_size"})
ADMIN_PREFIXES = ("/collective_rpc", "/admin/")


def admin_path(raw_path: str) -> bool:
    """True for a request path (query included or not) that names an engine admin route, or that has a '.' / '..'
    segment. Matched on the path as the engine's HTTP stack routes it: percent-decoded (Starlette matches the decoded
    path: /admin%2Fhot_sched reaches /admin/hot_sched), repeated slashes collapsed, a trailing slash ignored. A dot
    inside a segment (/v1/models.json) is not a dot segment."""
    import urllib.parse
    if not isinstance(raw_path, str):
        return True
    if "://" in raw_path.split("?", 1)[0]:         # absolute-form request target: POST http://host/admin/...
        try:
            raw_path = urllib.parse.urlsplit(raw_path).path or "/"
        except ValueError:
            return True
    p = urllib.parse.unquote(raw_path.split("?", 1)[0].split("#", 1)[0])
    p = re.sub(r"/{2,}", "/", p)
    if any(seg in (".", "..") for seg in p.split("/")):
        return True       # a '.' / '..' segment: refused outright, in case an engine-side stack normalises it away
    q = p.rstrip("/") or "/"
    return q in ENGINE_ADMIN or q == "/admin" or any(p.startswith(x) or q == x.rstrip("/") for x in ADMIN_PREFIXES)


# The ONLY routes a client reaches (an allowlist fails closed on the next vLLM bump; a denylist
# fails open). (method, canonical path) -> "relay" (to the engine, as exactly that path) or "front" (answered by the
# front itself, never relayed). GET /info is front-own: DEPLOY documents it and the router + supervisor read the mode.
CLIENT_ROUTES = {("POST", "/v1/completions"): "relay", ("POST", "/v1/chat/completions"): "relay",
                 ("GET", "/v1/models"): "relay", ("GET", "/version"): "relay", ("POST", "/tokenize"): "relay",
                 ("POST", "/detokenize"): "relay",
                 ("GET", "/health"): "front", ("GET", "/ready"): "front", ("GET", "/info"): "front"}


def canonical_path(raw: str) -> str | None:
    """The one path form that is checked AND forwarded: absolute-form -> its path; query and fragment dropped; one
    percent-decode (as the engine's stack routes it); repeated slashes collapsed; a trailing slash dropped. None for
    a '.' / '..' segment or a byte no client route has (%, ';', backslash, ASCII control chars)."""
    import urllib.parse
    if not isinstance(raw, str):
        return None
    if "://" in raw.split("?", 1)[0]:
        try:
            raw = urllib.parse.urlsplit(raw).path or "/"
        except ValueError:
            return None
    p = urllib.parse.unquote(raw.split("#", 1)[0].split("?", 1)[0])
    if any(ch in p for ch in ("%", ";", "\\")) or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in p):
        return None
    p = re.sub(r"/{2,}", "/", p)
    if not p.startswith("/") or any(seg in (".", "..") for seg in p.split("/")):
        return None
    return p.rstrip("/") or "/"


OPERATOR_ROUTES = {("GET", "/metrics")}     # engine metrics: only with the operator key, never a client's
# Non-chat POST routes, per modality: the ONE fixed table. build.py writes a package's launch.nonchat_routes only from
# it (the recipe spec names modalities, never routes); the front and the router serve a route only when the baked
# package.json lists it AND it is in this table, only as POST. Nothing from a request, header or env var widens it.
# (SERVE_PACKAGE names which package.json is read, as for every other package field: not new.) Video job routes are
# not here: the front cannot record a queued-job ack as the call (serve.make_front refuses them).
NONCHAT_ROUTES_BY_MODALITY = {
    "tts": ("/v1/audio/speech",),
    "asr": ("/v1/audio/transcriptions",),          # no voice cell serves /v1/audio/translations
    "embed": ("/v1/embeddings",),                  # one modality per pooling endpoint: a cell opens only what it serves
    "rerank": ("/v1/rerank",),
    "score": ("/v1/score",),
    "image": ("/v1/images/generations", "/v1/images/edits"),
    "video": ("/v1/videos",),                      # create (POST); its job's poll + content are VIDEO_JOB_GET below
    "robot": ("/v1/get_action", "/v1/sessions", "/v1/end_session"),   # a robot policy API; its GETs are ROBOT_GET
}                                                  # below; only get_action is a recorded call (ROBOT_CHUNK)
NONCHAT_ROUTES_ALLOWED = frozenset(r for rs in NONCHAT_ROUTES_BY_MODALITY.values() for r in rs)
# A video package's job routes, GET only: the poll and the clip of ONE job, the id exactly the uuid4 string the engine
# issues (SGLang 1.0.0 video_api: str(uuid.uuid4())). Matched on the canonical path; any other /v1/videos* (the list,
# DELETE, a non-uuid id, an extra segment) stays refused. Served only when the package declares "/v1/videos".
VIDEO_CREATE = "/v1/videos"
VIDEO_JOB_GET = re.compile(r"/v1/videos/[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}(/content)?")


ROBOT_CHUNK = "/v1/get_action"       # one observation in, one action chunk out: the robot call the front records
# A robot package's GET routes (readiness, model list, scheduler stats), served only when the package
# declares ROBOT_CHUNK. /v1/ready is answered by the front itself until the server is ready (the API's starting doc).
ROBOT_GET = frozenset(("/v1/ready", "/v1/environments/models", "/v1/stats"))


def robot_get(method: str, p: str | None, nonchat: frozenset) -> bool:
    """GET of a declared robot package's API path (canonical p)."""
    return (method == "GET" and p in ROBOT_GET and ROBOT_CHUNK in nonchat and ROBOT_CHUNK in NONCHAT_ROUTES_ALLOWED)


def video_job_get(method: str, p: str | None, nonchat: frozenset) -> bool:
    """GET of one declared video job's poll or content path (canonical p)."""
    return (method == "GET" and p is not None and VIDEO_CREATE in nonchat and VIDEO_CREATE in NONCHAT_ROUTES_ALLOWED
            and VIDEO_JOB_GET.fullmatch(p) is not None)


def nonchat_routes(pkg: dict | None) -> frozenset:
    """The package's declared non-chat POST routes; a declared route outside NONCHAT_ROUTES_ALLOWED is refused (raise),
    never dropped silently (a package that names one is wrong, and serving it without the route would 404 quietly)."""
    raw = ((pkg or {}).get("launch") or {}).get("nonchat_routes")
    if raw is None:
        return frozenset()
    if not isinstance(raw, (list, tuple, set, frozenset)):
        raise ValueError(f"launch.nonchat_routes must be a sequence or set of route strings, got {type(raw).__name__}")
    if any(not isinstance(r, str) for r in raw):
        raise ValueError("launch.nonchat_routes entries must all be strings")
    got = frozenset(raw)
    bad = sorted(got - NONCHAT_ROUTES_ALLOWED)
    if bad:
        raise ValueError(f"launch.nonchat_routes {bad} are not routes a package may declare "
                         f"(allowed: {sorted(NONCHAT_ROUTES_ALLOWED)})")
    return got


def client_route(method: str, raw: str, metrics_ok: bool = False, nonchat: frozenset = frozenset()) -> str | None:
    """The canonical path to serve or forward for this (method, raw target), or None (refuse). The front and the
    router forward ONLY this return value, so they can never check one form and forward another.
    metrics_ok: the caller checked the separate operator key; only then does GET /metrics route."""
    if admin_path(raw):
        return None
    p = canonical_path(raw)
    if p is None:
        return None
    k = (method, p)                     # HTTP methods are case-sensitive: "get" is not GET (never upper-cased)
    declared = method == "POST" and p in nonchat and p in NONCHAT_ROUTES_ALLOWED   # the package's own, never a request's
    return p if (k in CLIENT_ROUTES or declared or video_job_get(method, p, nonchat) or robot_get(method, p, nonchat)
                 or (metrics_ok and k in OPERATOR_ROUTES)) else None


METRICS_KEY_HEADER = "X-Metrics-Key"      # the operator key's header (never Authorization: the client key's)


def operator_key_ok(headers) -> bool:
    """The request carries the operator key SERVE_METRICS_KEY in X-Metrics-Key, compared in constant time.
    Unset, empty, or equal to the client key SERVE_API_KEY = never (a client key must not open /metrics). The
    autoscale supervisor mints one per container when the operator sets none; never logged."""
    import hmac
    want = os.environ.get("SERVE_METRICS_KEY") or ""
    if not want or want == (os.environ.get("SERVE_API_KEY") or ""):
        return False
    return hmac.compare_digest((headers.get(METRICS_KEY_HEADER) or "").encode(), want.encode())


def route_refusal(method: str, raw: str, nonchat: frozenset = frozenset()) -> int:
    """The status for a refused target: 405 when the path is listed under another method (a declared non-chat route is
    listed as POST), else 404."""
    p = canonical_path(raw)
    listed = any(q == p for _, q in CLIENT_ROUTES) or (p in nonchat and p in NONCHAT_ROUTES_ALLOWED) \
        or video_job_get("GET", p, nonchat) or robot_get("GET", p, nonchat)   # a declared GET path under another method: 405
    return 405 if p is not None and listed and not admin_path(raw) else 404


DRAIN_MAX = 8 << 20      # bytes a refusal reads off an unread body of known length before it closes
DRAIN_S = 2.0            # one deadline, seconds, for that whole read
MAX_BODY = 64 << 20      # the largest request body either layer accepts: above it, 413 before any read
HEADER_S = 10.0          # a request line + headers must arrive within this (request 1: from accept; later: from its first byte)
IDLE_S = 30.0            # a client connection that sends no byte for this long is closed (headers, body, keep-alive idle)
BODY_BASE_S = 10.0       # a request body must arrive within BODY_BASE_S + its length / BODY_MIN_RATE ...
BODY_MIN_RATE = 64 << 10  # ... bytes / s: a 4 MiB prompt has 74 s; a 1 B/s drip is cut at ~10 s (-> 408 + close)


_REAPER_MAX_S = 86400.0 * 365


def _check_nonneg_int(val, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{name} must be a non-negative int, got {val!r}")
    return val


def _check_finite(val, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    if val < 0 or (not allow_zero and val == 0):
        raise ValueError(f"{name} must be {'>= 0' if allow_zero else '> 0'}, got {val!r}")
    return float(val)


def body_deadline_s(content_length: int) -> float:
    """Seconds a request body of content_length bytes may take to arrive (both layers, one rule)."""
    n = _check_nonneg_int(content_length, "content_length")
    return BODY_BASE_S + n / BODY_MIN_RATE


class Reaper:
    """ONE thread over a deadline heap: arm(sock, seconds) before a body read, disarm(token) after it. A socket still
    armed at its deadline gets shutdown(SHUT_RD): the pending read returns short, and the handler can still write its
    408. Per request: one heap push and one cancel under a lock, no thread per request, no work per chunk."""

    def __init__(self):
        import heapq
        import threading
        self._heapq, self._lock = heapq, threading.Condition()
        self._heap, self._live = [], {}
        self.fired = 0
        threading.Thread(target=self._run, daemon=True, name="body-reaper").start()

    def arm(self, sock, seconds: float) -> int:
        import time as _t
        s = _check_finite(seconds, "seconds", allow_zero=True)
        if s > _REAPER_MAX_S:
            raise ValueError(f"seconds must be <= {_REAPER_MAX_S}, got {seconds!r}")
        with self._lock:
            tok = next(_TOKENS)             # process-unique: no two arms share a token, whatever the instance
            self._live[tok] = sock
            self._heapq.heappush(self._heap, (_t.monotonic() + s, tok))
            self._lock.notify()
            return tok

    def disarm(self, tok: int) -> bool:
        """True iff this disarm came BEFORE the deadline fired (one atomic pop under the lock). False: the socket was
        already shut, so the caller must not handle the request, even if its read completed."""
        with self._lock:
            return self._live.pop(tok, None) is not None   # its heap entry is skipped when it comes up

    def still_live(self, tok: int) -> bool:
        """True while tok is armed and has not fired (a read under the lock; nothing is disarmed)."""
        with self._lock:
            return tok in self._live

    def _run(self):
        import socket as _s
        import time as _t
        with self._lock:
            while True:
                while self._heap and self._heap[0][1] not in self._live:
                    self._heapq.heappop(self._heap)
                if not self._heap:
                    self._lock.wait()
                    continue
                due, tok = self._heap[0]
                wait = due - _t.monotonic()
                if wait > 0:
                    self._lock.wait(wait)
                    continue
                self._heapq.heappop(self._heap)
                sock = self._live.pop(tok)          # still armed: under the lock, so a disarmed read is never cut
                self.fired += 1
                try:
                    sock.shutdown(_s.SHUT_RD)
                except OSError:
                    pass


import itertools as _itertools  # noqa: E402
import threading as _threading  # noqa: E402

_TOKENS = _itertools.count()      # ONE token counter for the process (shared by any Reaper)
_REAPER = None
_REAPER_LOCK = _threading.Lock()


def reaper() -> Reaper:
    """The process's ONE reaper. Created under a lock, so concurrent first callers get the same instance; the front
    and the router call it at setup, before serving, so no handler thread ever creates it."""
    global _REAPER
    with _REAPER_LOCK:
        if _REAPER is None:
            _REAPER = Reaper()
        return _REAPER


def read_body(handler, n: int, idle_s: float = IDLE_S, min_rate: float = BODY_MIN_RATE,
              grace_s: float = BODY_BASE_S):
    """A body of n bytes in chunks against the same two bounds (for a layer off the measured path: the router):
    returns the bytes, or 'idle' (no byte for idle_s) / 'slow' (not all in by grace_s + n / min_rate). Both -> 408."""
    import time as _t
    n = _check_nonneg_int(n, "n")
    idle_s = _check_finite(idle_s, "idle_s")
    min_rate = _check_finite(min_rate, "min_rate")
    grace_s = _check_finite(grace_s, "grace_s", allow_zero=True)
    end, got, parts = _t.monotonic() + grace_s + n / min_rate, 0, []
    try:
        while got < n:
            wait = min(idle_s, end - _t.monotonic())
            if wait <= 0:
                return "slow"
            handler.connection.settimeout(wait)
            chunk = handler.rfile.read1(min(n - got, 65536))
            if not chunk:
                return "slow" if _t.monotonic() >= end else "idle"
            parts.append(chunk)
            got += len(chunk)
    except OSError:
        return "slow" if _t.monotonic() >= end else "idle"
    finally:
        try:
            handler.connection.settimeout(idle_s)
        except OSError:
            pass
    return b"".join(parts)


def drain_then_close(handler, content_length, cap: int = DRAIN_MAX, deadline: float = DRAIN_S) -> str:
    """After a refusal is written: read and drop the request body nobody read, then close. The front and the router
    call this ONE function. content_length: the length the framing check parsed, or None when it is ambiguous
    (Transfer-Encoding, several or a malformed Content-Length), which is never read: the smuggling path.
    Returns 'drained' | 'over_cap' | 'deadline' | 'framing', and EVERY result leaves close_connection = True, so a
    connection never stays open with unread bytes; the drain changes only when the close happens."""
    import time as _t
    handler.close_connection = True
    cap = _check_nonneg_int(cap, "cap")
    deadline = _check_finite(deadline, "deadline", allow_zero=True)
    if isinstance(content_length, bool) or not isinstance(content_length, int) or content_length < 0:
        return "framing"
    if content_length > cap:
        return "over_cap"
    left, end = content_length, _t.monotonic() + deadline
    try:
        handler.wfile.flush()
        while left > 0:
            wait = end - _t.monotonic()
            if wait <= 0:
                return "deadline"
            handler.connection.settimeout(wait)
            chunk = handler.rfile.read1(min(left, 65536))
            if not chunk:
                return "drained"          # the sender closed: nothing left to read
            left -= len(chunk)
    except OSError:                       # the deadline (socket timeout) or a reset
        return "deadline"
    return "drained"


_LINE_RE = re.compile(rb"[\x21-\x7e]+ [\x21-\x7e]+ HTTP/1\.[01]")
BAD_REQUEST_LINE = b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"


def request_line_ok(raw: bytes) -> bool:
    """Exactly METHOD SP TARGET SP HTTP/1.0 or HTTP/1.1. Anything else (a 2-word HTTP/0.9 line, 1 or 4+ words, another
    version, non-SP whitespace, or control bytes) would be answered by the stdlib with NO status line or headers
    (http.server keeps HTTP/0.9) or misparsed: both layers refuse it with BAD_REQUEST_LINE instead."""
    if not isinstance(raw, (bytes, bytearray)):
        return False
    line = raw[:-2] if raw.endswith(b"\r\n") else (raw[:-1] if raw.endswith(b"\n") else raw)
    return not line or _LINE_RE.fullmatch(line) is not None


def refuse_request_line(handler) -> None:
    """One literal 400 with a status line + headers, then close (never a headerless answer)."""
    handler.close_connection = True
    try:
        handler.wfile.write(BAD_REQUEST_LINE)
        handler.wfile.flush()
    except OSError:
        pass


def say(*a):
    print("[recipe]", *a, file=sys.stderr, flush=True)

