"""router: one OpenAI endpoint in front of N recipe servers, sending requests that share a prompt prefix to the same
server so its prefix cache hits (the algorithm of the kv-sched router study: longest cached prefix, under a load guard).

    router --replicas http://192.0.2.1:8000,http://192.0.2.2:8000 [--port 8080] [--policy round-robin|prefix]
           [--balance 2] [--block-chars 1024]

Prefix match: each prompt (raw `prompt`, or the chat `messages` serialized in order) is cut into blocks of
--block-chars characters; a block's key hashes it with every block before it. The router remembers, per server, the
block keys it sent there (LRU). A request goes to the ready server with the longest run of matching leading blocks,
among the servers whose open requests are at most --balance above the least loaded one; ties go to the least loaded.
Only servers whose /ready answers 200 get new requests, so a server that is draining (SIGTERM) or warming up is skipped:
upgrade one server at a time and the endpoint stays up.
Routes: /health (the router), /ready (200 while at least one server is ready), /router/stats (per server: ready,
requests, open, prefix blocks matched, engine load; and the autoscale load: running + waiting summed, desired servers);
everything else is relayed, streams chunk by chunk.

Membership: --replicas is a fixed list; --replicas-dns HOST:PORT re-resolves HOST every poll (a Kubernetes headless
Service: one address per ready pod), so servers an autoscaler adds or removes join and leave on their own; the
`autoscale` supervisor sets the list itself. A server that leaves keeps relaying the requests it already has.
Load: each ready server's /metrics (vllm:num_requests_running + _waiting; SERVE_API_KEY sent when set), else the
router's own open count for it. With --per-server-users N: desired = ceil(load / N) within [--min, --max] (scale.py).
"""
from __future__ import annotations

import errno
import hashlib
import hmac
import http.client
import http.server
import json
import math
import os
import re
import resource
import signal
import socketserver
import sys
import socket
import uuid
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict, deque

import affinity
import scale
try:
    import worldstate
except ImportError:
    worldstate = None
from common import PACKAGE, nonchat_routes, package
from common import (CLIENT_ROUTES, HEADER_S, IDLE_S, MAX_BODY, METRICS_KEY_HEADER, admin_path, canonical_path, client_route,
                    drain_then_close, operator_key_ok, reaper, read_body, refuse_request_line, request_line_ok, route_refusal, say)


CAPTURE_LEASE_S = 600.0        # T3-b: the capture ring's default lease (the wave renews it every tick)
CAPTURE_LEASE_MAX_S = 3600.0   # no caller can hold client prompts longer than this without renewing


# R5 H3: client data never crosses a network in clear. A replica on another host must be https (TLS 1.3 only, X25519MLKEM768
# first, every classic group logged as hop 'router-replica'); plaintext http is allowed to a loopback replica only.
REPLICA_FIX = ("put each replica behind TLS (https://, e.g. a TLS front on the replica's host; --replicas-ca for your own CA) "
               "or run the router on the replica's host with a loopback URL")
REPLICA_CA = None          # --replicas-ca: the CA file the https replicas' certificates chain to (None = the system store)
REPLICA_TLS_NAME = None    # --replicas-dns with https: the DNS name the replicas' certificates are checked against
                           # (the router connects to each resolved IP; a certificate for the service name verifies)
# The REFUSAL ships only in the same release as the engine-side TLS terminator (so no release
# makes a multi-host Kubernetes deployment refuse to start). Until then: "warn" = a named WARNING per plaintext off-host
# replica (at start and when a DNS poll finds one), never a refusal. Flip to "refuse" with the terminator.
PLAINTEXT_REPLICA_POLICY = "warn"
_REPLICA_CTX = []


def _loopback(host: str) -> bool:
    import ipaddress
    host = (host or "").lower().strip("[]")
    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if getattr(ip, "ipv4_mapped", None) is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback


def replica_refusal(url: str) -> str | None:
    """None if URL may carry client data, else the named refusal (with the supported setup)."""
    u = urllib.parse.urlsplit(url)
    scheme = u.scheme.lower()
    if scheme == "https" or (scheme == "http" and _loopback(u.hostname or "")):
        return None
    if scheme not in ("http", "https"):
        return f"replica {url!r}: the scheme must be https (or http to a loopback host)"
    return (f"a plaintext replica http://{u.hostname}: client data and the key cross the network in clear. "
            f"Supported: {REPLICA_FIX}")


def refusing() -> bool:
    return PLAINTEXT_REPLICA_POLICY == "refuse"


def _replica_ctx():
    if not _REPLICA_CTX:
        import pqtls
        _REPLICA_CTX.append(pqtls.client_context(pqtls.HandshakeLog("router-replica", sink=pqtls.stderr_sink("router")),
                                                 cafile=REPLICA_CA))
    return _REPLICA_CTX[0]


def _ip_literal(host: str) -> bool:
    import ipaddress
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def replica_tls_name(dns, scheme: str) -> str | None:
    """The name DNS-resolved https replicas are verified against: the --replicas-dns host, unless it is itself an IP."""
    return dns[0] if dns and scheme == "https" and not _ip_literal(dns[0]) else None


class _NamedHTTPS(http.client.HTTPSConnection):
    """HTTPS to an IP address, with the certificate checked against tls_name (SNI + hostname verification)."""
    def __init__(self, host, port, tls_name, **kw):
        super().__init__(host, port, **kw)
        self._tls_name = tls_name

    def connect(self):
        http.client.HTTPConnection.connect(self)
        self.sock = self._context.wrap_socket(self.sock, server_hostname=self._tls_name)


def open_url(url: str, method: str = "GET", body: bytes | None = None, headers: dict | None = None,
             connect_s: float = 5.0, read_s: float = 3600.0, on_connect=None):
    """(connection, response) with a SHORT connect timeout and a long read timeout. A server that is gone without a
    reset (a deleted pod's address that DNS still returns for a while) fails in connect_s, not after the OS's
    connect timeout (much longer), so the request goes to another server at once."""
    u = urllib.parse.urlsplit(url)
    if refusing() and replica_refusal(url):       # belt and braces: no path reaches a plaintext off-host replica
        raise ConnectionRefusedError("refusing " + replica_refusal(url))
    if u.scheme == "https":
        if REPLICA_TLS_NAME and _ip_literal(u.hostname or ""):     # a DNS-resolved replica: verify the DNS name
            conn = _NamedHTTPS(u.hostname, u.port or 443, REPLICA_TLS_NAME, timeout=connect_s, context=_replica_ctx())
        else:
            conn = http.client.HTTPSConnection(u.hostname, u.port or 443, timeout=connect_s, context=_replica_ctx())
    else:
        conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=connect_s)
    try:
        conn.connect()
        conn.sock.settimeout(read_s)
        if on_connect is not None:          # e.g. start watching the client: it may hang up while the engine queues
            on_connect(conn)
        conn.request(method, (u.path or "/") + (f"?{u.query}" if u.query else ""), body=body, headers=headers or {})
        return conn, conn.getresponse()
    except BaseException:
        conn.close()
        raise


def client_hung_up(sock) -> bool:
    """True when the client closed its side (EOF), so an engine request made for it should be aborted. A readable
    socket with pending bytes (a pipelined next request) is NOT a hang-up; only a zero-byte peek is. LIMIT:
    a client that half-closes its write side before reading is treated as gone (its request is aborted)."""
    import select
    import socket as _s
    try:
        # poll, not select: select raises ValueError for any fd >= FD_SETSIZE (1024), i.e. past ~500 open users.
        p = select.poll()
        p.register(sock, select.POLLIN)
        if not p.poll(0):
            return False
        return sock.recv(1, _s.MSG_PEEK | _s.MSG_DONTWAIT) == b""
    except BlockingIOError:
        return False
    except (OSError, ValueError):
        # ValueError: the handler already closed this socket (fileno() == -1); nobody is left to answer.
        return True


def _raise_nofile(target: int = 65536) -> None:
    """Raise soft RLIMIT_NOFILE so 512/1024+ concurrent users (2 FDs each) do not hit EMFILE at the 1024 default."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = target if hard == resource.RLIM_INFINITY else min(target, hard)
        if want > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
    except (OSError, ValueError):
        pass


def prompt_text(body: dict) -> str:
    if not isinstance(body, dict):
        return ""
    if isinstance(body.get("prompt"), str):
        return body["prompt"]
    if isinstance(body.get("messages"), list):
        return json.dumps([[m.get("role"), m.get("content")] if isinstance(m, dict) else m for m in body["messages"]],
                          ensure_ascii=False)
    p = body.get("prompt")
    return json.dumps(p) if p is not None else ""


STOCK_STATS_KEY = "stock_fallback"  # /router/stats JSON key for --stock-replicas pool (not a launch choice)
STOCK_GRAMMAR_KEYS = (
    "regex", "ebnf", "json_schema", "structural_tag",
    "guided_json", "guided_regex", "guided_choice", "guided_grammar",
    "guided_whitespace_pattern", "structured_outputs",
)
STOCK_MM_TOP_KEYS = ("image_data", "video_data", "audio_data", "multi_modal_data")
STOCK_MM_PART_TYPES = frozenset((
    "image_url", "image", "input_image",
    "video_url", "video", "input_video",
    "audio_url", "audio", "input_audio",
    "file",
))
STOCK_MM_PART_KEYS = ("image_url", "image", "video_url", "video", "input_audio", "audio_url", "audio")


def _stock_num(v, default: float) -> float:
    if isinstance(v, bool) or v is None:
        return default
    try:
        x = float(v)
    except OverflowError:
        return float("inf") if v > 0 else float("-inf")
    except (TypeError, ValueError):
        return default
    return default if math.isnan(x) else x


def _req_int(v, name: str, lo: int) -> int:
    if isinstance(v, bool):
        raise ValueError(f"{name} must be an integer >= {lo}")
    if isinstance(v, int):
        x = v
    elif isinstance(v, float):
        if not math.isfinite(v) or not v.is_integer():
            raise ValueError(f"{name} must be an integer >= {lo}")
        x = int(v)
    else:
        try:
            x = int(v)
            if not isinstance(v, (str, bytes, bytearray)) and x != v:
                raise ValueError("non-integral")
        except (TypeError, ValueError, OverflowError) as e:
            raise ValueError(f"{name} must be an integer >= {lo}") from e
    if x < lo or x > sys.maxsize:
        raise ValueError(f"{name} must be in [{lo}, {sys.maxsize}]")
    return x


def _req_finite_float(v, name: str, *, pos: bool = False) -> float:
    if isinstance(v, bool):
        raise ValueError(f"{name} must be finite")
    try:
        x = float(v)
    except (TypeError, ValueError, OverflowError) as e:
        raise ValueError(f"{name} must be finite") from e
    if not math.isfinite(x) or (pos and x <= 0.0):
        raise ValueError(f"{name} must be finite" + (" and > 0" if pos else ""))
    return x


def _multimodal_reason(body) -> str | None:
    """Return 'multimodal:<kind>' when an OpenAI/SGLang body carries multimodal input, else None."""
    if not isinstance(body, dict):
        return None
    for k in STOCK_MM_TOP_KEYS:
        if body.get(k) not in (None, False, "", [], {}):
            return "multimodal:" + k
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if not isinstance(m, dict):
                continue
            content = m.get("content")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    ptype = part.get("type")
                    if isinstance(ptype, str) and ptype.lower() in STOCK_MM_PART_TYPES:
                        return "multimodal:" + ptype.lower()
                    for mk in STOCK_MM_PART_KEYS:
                        if part.get(mk) not in (None, False, "", [], {}):
                            return "multimodal:" + mk
    return None


def has_multimodal_content(body) -> bool:
    """True when an OpenAI/SGLang request body carries multimodal input (safe on malformed inputs)."""
    return _multimodal_reason(body) is not None


def needs_stock(path: str, body) -> str | None:
    """Return a non-empty reason string when a chat/completions body must route to a stock server
    (e.g. multimodal, logprobs, grammar/structured output, strict/forced tools, penalties, min_p, min_tokens,
    logit_bias, custom logit processors, beam_width>1), else None (primary pool may serve it).
    Safe on malformed inputs: never raises."""
    if not isinstance(body, dict):
        return None
    p = (path or "").split("?", 1)[0].rstrip("/")
    if p not in ("/v1/chat/completions", "/v1/completions"):
        return None
    dicts = [body]
    eb = body.get("extra_body")
    if isinstance(eb, dict):
        dicts.append(eb)
    for d in dicts:
        mm = _multimodal_reason(d)
        if mm is not None:
            return mm
        lp = d.get("logprobs")
        # Completions request chosen-token logprobs even with zero alternatives.
        if p == "/v1/completions" and lp is not None and lp is not False:
            return "logprobs"
        # Any non-off logprobs value goes to stock: pydantic coerces "true"/"yes"/"1" to True and
        # top_logprobs True to 1, which the speculative engine rejects with HTTP 400 (matches conformance/needs_stock.py).
        tlp, tlpn = d.get("top_logprobs"), d.get("top_logprobs_num")
        if (lp not in (None, False, 0) or tlp is True or tlpn is True
                or _stock_num(tlp, 0.0) > 0.0
                or _stock_num(tlpn, 0.0) > 0.0
                or bool(d.get("return_logprob")) or bool(d.get("return_entropy"))):
            return "logprobs"
        if d.get("echo"):
            return "echo"
        rf = d.get("response_format")
        if isinstance(rf, dict) and rf.get("type") not in (None, "text"):
            return "response_format:" + str(rf.get("type"))
        for k in STOCK_GRAMMAR_KEYS:
            if d.get(k) not in (None, False, "", {}, []):
                return "grammar:" + k
        tools = d.get("tools") or []
        if not isinstance(tools, list):
            return "invalid:tools"
        tc = d.get("tool_choice")
        if tools and tc != "none":
            if tc == "required":
                return "tool_choice:required"
            if isinstance(tc, dict):
                return "tool_choice:named"
            for t in tools:
                if not isinstance(t, dict):
                    continue
                fn = t.get("function")
                if t.get("strict") or (isinstance(fn, dict) and fn.get("strict")):
                    return "tools:strict"
        for k, neutral in (("frequency_penalty", 0.0), ("presence_penalty", 0.0), ("repetition_penalty", 1.0)):
            if k in d and d[k] is not None and _stock_num(d[k], neutral) != neutral:
                return "penalty:" + k
        if _stock_num(d.get("min_p"), 0.0) > 0.0:
            return "min_p"
        for k in ("min_tokens", "min_new_tokens"):
            if _stock_num(d.get(k), 0.0) > 0.0:
                return k
        if d.get("logit_bias") is not None:
            return "logit_bias"
        tk = d.get("top_k")
        if tk is not None and not isinstance(tk, bool):
            tk_n = _stock_num(tk, -1.0)
            if tk_n > 2147483647:
                return "top_k:int32"
            if tk_n != -1.0 and tk_n < 1.0:
                return "top_k:" + str(tk)
        if d.get("custom_logit_processor") or d.get("logits_processors"):
            return "custom_logit_processor"
        for k in ("input_embeds", "lora_path", "return_hidden_states", "return_routed_experts",
                  "return_sampling_mask", "use_beam_search"):
            if d.get(k) not in (None, False, "", [], {}):
                return "sglang_ext:" + k
        if _stock_num(d.get("beam_width"), 1.0) > 1.0:
            return "sglang_ext:beam_width"
    return None


# 1,024 characters (~250 tokens): a 6,000-char block needed a 12,000-char shared prefix before --min-match-blocks 2
# let affinity win, so a ~1,700-token shared prefix routed by rotation (measured: ~40% of shared requests missed their
# warm server; 1,024 saw all of them). The per-server LRU (cap keys) holds 6x fewer prompts, still far more text than
# the engine's KV cache.
DEFAULT_BLOCK_CHARS = 1024
DEFAULT_HOME_TTL_S = 600.0
DEFAULT_HOME_IDLE_RESET_S = 5.0
# Keep deep warm prefix matches (>= 16 blocks = 16 KB, ~4k tokens) sticky on their warm replica even when their
# home entry has expired, rather than spilling them cold to avoid a +1 home/open skew (hard balance cap still applies).
DEFAULT_STALE_KEEP_BLOCKS = 16


def block_keys(text: str, block: int) -> list[str]:
    keys, h = [], hashlib.blake2b(digest_size=12)
    for i in range(0, len(text) - block + 1, block):
        h.update(text[i:i + block].encode())
        keys.append(h.copy().hexdigest())
    return keys


ROLES = ("mixed", "prefill", "decode")
# the first (prefill) leg of a P/D request, as vLLM's P/D proxies send it (NixlConnector): the producer computes the
# prompt's KV and returns kv_transfer_params, which the decode leg carries
PREFILL_KV = {"do_remote_decode": True, "do_remote_prefill": False, "remote_engine_id": None, "remote_block_ids": None,
              "remote_host": None, "remote_port": None}
PREFILL_DROP = ("stream_options", "min_tokens", "min_completion_tokens")


def prefill_body(body: dict) -> bytes:
    """The prefill leg's body: the client's request, non-streamed, one token, the producer's kv_transfer_params."""
    b = {k: v for k, v in body.items() if k not in PREFILL_DROP}
    b.update(stream=False, max_tokens=1, kv_transfer_params=dict(PREFILL_KV))
    if "max_completion_tokens" in b:
        b["max_completion_tokens"] = 1
    return json.dumps(b).encode()


class Replica:
    def __init__(self, url: str, cap: int, member_gen: int = 0):
        self.url, self.cap = url.rstrip("/"), cap
        self.member_gen = member_gen  # unique per Router membership life; distinguishes a replacement at a reused URL
        self.ready = False
        self.ready_since = None   # unix time of its last not-ready -> ready turn
        self.bad_polls = 0        # timeouts / connect errors in a row (2 take it out)
        self.not_ready_polls = 0  # polls that did not answer 200, ever
        self.refused_connects = 0 # requests it refused (connect error or 503) and that went elsewhere
        self.load = None          # the engine's running + waiting (None: /metrics unreadable, use open)
        self.mode = None          # the mode its /info reports (a package with modes), read when it turns ready
        self.static_mode = None   # router --modes (mode-affinity over bare engines); /info's mode wins when it has one
        self.open = 0
        self.open_prefill = 0     # prefix-work policy: uncached prompt chars still awaiting first byte
        self.requests = 0
        self.matched = 0
        self.weight = 1.0         # T3-b: its share vs a full replica (0 = drained / held, 0 < w < 1 = canary / ramp)
        self.credit = 0.0         # the deterministic accumulator behind a partial weight (no RNG)
        self.outcomes: deque = deque(maxlen=20000)   # T3-b: (t_done, ttft_ms or None, ok) per relayed request
        self.by_score = 0         # prefix policy: picks won by a matched history
        self.by_rotation = 0      # prefix policy: picks by rotation among the least loaded
        self.by_work = 0          # prefix-work policy: picks minimizing queued + uncached prefill work
        self.blocks: OrderedDict[str, None] = OrderedDict()
        self.homes: OrderedDict[str, float] = OrderedDict()  # least-homes policy: distinct conversation home keys -> last_seen monotonic
        self.boot = None          # the server's boot id (the autoscale supervisor's): a new boot resets the counters
        self.role = "mixed"       # P/D: "prefill" (first leg only), "decode" (gets the KV), "mixed" (whole requests)
        self.streams = set()      # --stall-s: upstream connections relaying a response now
        self.progress_t = 0.0     # --stall-s: last upstream byte (or first open stream start) on this server
        self.stalled_until = 0.0  # --stall-s: an ejected hung server stays out until then, even at /health 200
        self.stalls = 0

    def take(self) -> bool:
        """A partial-weight replica's turn: eligible on a deterministic `weight` fraction of picks (T3-b spec v2 [R1])."""
        if self.weight >= 1:
            return True
        if self.weight <= 0:
            return False
        self.credit += self.weight
        if self.credit >= 1:
            self.credit -= 1
            return True
        return False

    def score(self, keys: list[str]) -> int:
        n = 0
        for k in keys:
            if k not in self.blocks:
                break
            n += 1
        return n

    def reboot(self, boot) -> None:
        """A new server life on the same URL (a supervisor restart): counters since THIS boot (an arm's cold-start proof
        reads requests == 0 since boot)."""
        self.boot, self.requests, self.matched, self.by_score, self.by_rotation, self.by_work = boot, 0, 0, 0, 0, 0
        self.blocks.clear()
        self.homes.clear()

    def remember(self, keys: list[str]) -> None:
        for k in keys:
            self.blocks[k] = None
            self.blocks.move_to_end(k)
        while len(self.blocks) > self.cap:
            self.blocks.popitem(last=False)

    def remember_home(self, home_key: str, now: float | None = None) -> None:
        self.homes[home_key] = time.monotonic() if now is None else now
        self.homes.move_to_end(home_key)
        while len(self.homes) > self.cap:
            self.homes.popitem(last=False)

    def prune_homes(self, now: float, ttl_s: float) -> None:
        if ttl_s <= 0:
            return
        while self.homes:
            _, ts = next(iter(self.homes.items()))
            if now - ts > ttl_s:
                self.homes.popitem(last=False)
            else:
                break


def bodies_sha(raws) -> str:
    """the name of a replayed prompt set: sha256 over each body's sha256, IN ORDER (no content)"""
    import hashlib
    return hashlib.sha256(b"".join(hashlib.sha256(r).digest() for r in raws)).hexdigest()


def first_divergence(equal: bool, ta, tb):
    """the first token position where two greedy outputs differ: None if they are identical. Unequal outputs whose
    tokens are unavailable -> 0 (fail closed: counted as an early divergence). If one token list is a prefix of the
    other, d = the shorter length."""
    if equal:
        return None
    if not isinstance(ta, list) or not isinstance(tb, list):
        return 0
    for j, (x, y) in enumerate(zip(ta, tb)):
        if x != y:
            return j
    return min(len(ta), len(tb))


VJOB_TTL_S = 6 * 3600       # a video job's map entry lives this long after its create (a generation takes minutes)
VJOB_MAX = 20000            # at most this many open jobs remembered; the oldest is evicted first
VJOB_ID = re.compile(r"/v1/videos/([0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12})(?:/.*)?")


def resume_cut_from_env():
    """ROUTER_RESUME_CUT: unset or any other value = on; 0, false, no, off (any case) = off."""
    return os.environ.get("ROUTER_RESUME_CUT", "1").strip().lower() not in ("0", "false", "no", "off")


def _client_key_ok(headers, expected: str) -> bool:
    """Constant-time Bearer token check for inbound client API authentication."""
    if not expected:
        return True
    if hasattr(headers, "get_all"):
        vals = headers.get_all("Authorization") or []
        if len(vals) != 1:
            return False
        auth = vals[0] or ""
    else:
        auth = headers.get("Authorization") or ""
    if not auth.startswith("Bearer "):
        return False
    return hmac.compare_digest(auth[7:].encode("utf-8"), expected.encode("utf-8"))


class Router:
    def __init__(self, urls, policy="round-robin", balance=2, block=DEFAULT_BLOCK_CHARS, cap=200_000, ready_path="/ready",
                 wait_ready_s=10.0, dns=None, per_server=None, lo=1, hi=None, ready_min="1", ready_timeout=10.0,
                 debug_picks=False, connect_timeout=5.0, min_match=2, overflow=16, modes=None,
                 work_open_weight=500, stock_urls=(), stock_ready_path: str | None = None,
                 max_open=0, max_open_per_replica=0,
                 home_ttl_s: float = DEFAULT_HOME_TTL_S,
                 home_idle_reset_s: float = DEFAULT_HOME_IDLE_RESET_S,
                 client_api_key: str | None = None,
                 clock=time.monotonic):
        if not (0.0 <= float(home_ttl_s) < float("inf")):
            raise ValueError(f"home_ttl_s {home_ttl_s!r}: want a finite number >= 0")
        if not (0.0 <= float(home_idle_reset_s) < float("inf")):
            raise ValueError(f"home_idle_reset_s {home_idle_reset_s!r}: want a finite number >= 0")
        self.nonchat = frozenset()      # the package's declared non-chat POST routes (main() sets it from package.json)
        self.cap = cap
        # T3-b [R1]: the router weight belongs to the URL, not the Replica object. A rolled server LEAVES membership and
        # rejoins as a new Replica; its hold must survive that (review item A), so set_weight records it here
        # (even for a url not currently a member: the supervisor holds BEFORE the server rejoins) and set_members applies
        # it to every Replica it creates.
        self.weights: dict[str, float] = {}
        self._next_member_gen = 0
        self.reps = [self._new_replica(u) for u in urls]
        self.stock_reps = [self._new_replica(u) for u in stock_urls]
        self.stock_ready_path = stock_ready_path or ready_path
        self.stock_routed = 0
        self.stock_unavailable = 0
        self.stock_reasons: dict[str, int] = {}
        # T3-b: the wave's capture ring of the last K client POST bodies (path, raw bytes): in memory only, never
        # logged, None = off (on only while a wave runs: /router/capture)
        self.capture: deque | None = None
        self.capture_on = False              # appending; False with a ring = FROZEN (the wave's fixed K bodies)
        self.capture_until: float | None = None   # LEASE: a ring nobody renews is dropped (a stopped wave does not retain
                                                  # client prompts in memory: least privilege, time-limited capture)
        self.dns = dns                       # (host, port): re-resolved every poll
        self.per_server, self.lo, self.hi = per_server, lo, hi
        self.key = os.environ.get("SERVE_API_KEY")
        raw_client_key = client_api_key if client_api_key is not None else (os.environ.get("CLIENT_API_KEY") or "")
        self.client_api_key = str(raw_client_key).strip()
        self.pending = 0                     # requests waiting here for a ready server
        self.extra = None                    # e.g. the autoscale supervisor's section of /router/stats
        self.world_transfer_bytes = None  # opt in only with a calibrated KV payload size
        self.on_mode = None                  # the supervisor's switch: POST /router/mode {"mode": M} (loopback client)
        self.on_step = None                  # T3-b: the supervisor's step API (roll / promote / rollback), loopback client
        self.on_roles = None                 # P/D: a supervisor that owns the roles takes POST /router/roles itself
        self.on_ready = None                 # optional callback fired when a replica flips not-ready -> ready
        self.on_drained = None               # optional callback fired when a removed replica finishes its last open request
        self._wake = threading.Event()       # wakes poll() early when new members join or on shutdown
        self.ready_path = ready_path         # /health for bare engines (vllm serve has no /ready)
        self.wait_ready_s = wait_ready_s     # how long a request waits for a ready server before a 503
        self.policy, self.balance, self.block = policy, balance, block
        self.lock = threading.Lock()
        self.pd = {"prefill_legs": 0, "prefill_local": 0, "prefill_errors": 0, "prefill_unconsumed": 0}   # P/D first legs
        self.rr: dict[tuple, int] = {}       # round-robin position per set of live servers
        self.ready_min = ready_min           # "1".."N" or "all": servers ready before the router's /ready is 200
        self.ready_timeout = ready_timeout
        self.connect_timeout = connect_timeout
        self.min_match = min_match           # prefix policy: leading blocks a server must hold to win over rotation
        self.work_open_weight = work_open_weight  # prefix-work: char-equivalent tie-break weight per open request
        self.seen, self.overflow = affinity.Seen(cap), overflow    # mode-affinity policy (split fleet)
        for r, m in zip(self.reps, modes or ()):  # --modes: a static mode per --replicas URL (bare engines, no /info)
            r.mode = r.static_mode = m
        self.why: dict[str, int] = {}
        self.debug_picks = debug_picks
        self.started = time.time()
        self.polled = False                  # a full first round of checks done (no /ready 200 before it)
        self.all_ready_since = None
        self.draining = False
        self.open = 0
        self.max_open = max(0, int(max_open))
        self.max_open_per_replica = max(0, int(max_open_per_replica))
        self.home_ttl_s = float(home_ttl_s)
        self.home_idle_reset_s = float(home_idle_reset_s)
        self._clock = clock
        self._idle_since: float | None = None
        self._stock_idle_since: float | None = None
        self.rejected_429 = 0
        self.rejected_429_per_replica = 0    # primary-pool subset of rejected_429 from max_open_per_replica cap
        self.truncated_streams = 0           # P2: an engine stream ended with no finish_reason: an explicit error
        # video job affinity: a job lives ONLY in the replica that answered its create, so its polls / clip / any
        # /v1/videos/<id>/... go to that replica. Per ROUTER process (a restart or a second router loses it: the 404
        # says so). Bounded: TTL + max entries, oldest evicted. The ids are kept in memory only, never logged.
        self.vjobs: OrderedDict = OrderedDict()          # job id -> (url, member_gen, boot, time recorded)
        self.vjob_ttl_s, self.vjob_max = VJOB_TTL_S, VJOB_MAX
        self.vjob_unrecorded = 0                          # a 2xx create answer without a readable id (counted)
        self.cut_streams = 0                 # the engine's stream broke mid-transfer: an explicit error
        # a cut chat stream continues on another server; env ROUTER_RESUME_CUT=0/false/no/off (or --no-resume-cut)
        # turns it off, read here too so a Router built without main() (autoscale) honours the env like the CLI does
        self.resume_cut = resume_cut_from_env()
        self.resumed_streams = 0             # cut chat streams finished on another server (client saw no error)
        self.resume_failed = 0               # resume tried and failed: the client got StreamCut
        self.client_gone = 0                 # the client hung up before its answer ended: the engine request was closed
        self.admin_refused = 0               # requests for an engine admin route, answered 404 here, never relayed
        # Optional shared world record written from router polls (engine /metrics + /ready)
        # and saved to $SERVE_WORLDSTATE after each poll when set.
        self.world = worldstate.empty() if worldstate is not None else None
        self.world_lock = threading.Lock()
        self.world_path = os.environ.get("SERVE_WORLDSTATE")

    def wake_poll(self) -> None:
        self._wake.set()

    def set_members(self, urls) -> None:
        """Make the server list exactly `urls` (order kept): new ones join not ready (the next poll checks /ready),
        gone ones stop getting requests; requests they already hold finish on their own relay."""
        want = [u.rstrip("/") for u in urls]
        with self.lock:
            have = {r.url: r for r in self.reps}
            added = any(u not in have for u in want)
            self.reps = [have.get(u) or self._new_replica(u) for u in want]
        if added:
            self.wake_poll()

    def _new_replica(self, url: str) -> Replica:
        self._next_member_gen += 1
        r = Replica(url, self.cap, member_gen=self._next_member_gen)
        r.weight = self.weights.get(r.url, 1.0)      # a held / canary url keeps its weight across a leave + rejoin
        return r

    def resolve(self) -> list[str]:
        import socket
        host, port = self.dns
        try:
            addrs = sorted({ai[4][0] for ai in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)})
        except OSError:
            with self.lock:
                return [r.url for r in self.reps]          # a DNS hiccup keeps the current list
        sch = getattr(self, "scheme", "http")
        urls = [f"{sch}://[{a}]:{port}" if ":" in a else f"{sch}://{a}:{port}" for a in addrs]
        bad = [u for u in urls if replica_refusal(u)]
        if bad and bad != getattr(self, "_refused_seen", None):
            self._refused_seen = bad
            say(f"router: refusing {replica_refusal(bad[0])} ({len(bad)} DNS address(es) left out)" if refusing() else
                f"router: WARNING: {replica_refusal(bad[0])} ({len(bad)} DNS address(es))")
        return [u for u in urls if not (refusing() and replica_refusal(u))]

    def check(self, r: Replica) -> None:
        """One /ready poll. A non-200 answer takes the server out at once (draining, warming up); a timeout or connect
        error only on the second in a row (one slow answer, e.g. the poll thread starved under load, is not a down
        server); a server never seen ready stays out until its first 200."""
        with self.lock:
            is_stock = r in self.stock_reps
            rpath = self.stock_ready_path if is_stock else self.ready_path
        try:
            conn, x = open_url(r.url + rpath, connect_s=min(self.connect_timeout, self.ready_timeout),
                               read_s=self.ready_timeout)
            x.read()
            conn.close()
            ok, answered, err = x.status == 200, True, None
            why = f"/ready {x.status}"      # any answer: 200 in, anything else out at once
        except (OSError, http.client.HTTPException) as e:
            if isinstance(e, OSError) and getattr(e, "errno", None) in (errno.EMFILE, errno.ENFILE):
                # Local router FD exhaustion must not falsely mark healthy replicas down.
                return
            ok, answered, err = False, False, e
        turned_ready = False
        log_msg = None
        with self.lock:
            if answered:
                r.bad_polls = 0
            else:
                r.bad_polls += 1
                why = f"poll {'timeout' if 'timed out' in str(err) else 'error'} ({err}), {r.bad_polls} in a row"
            if not ok:
                r.not_ready_polls += 1
            if ok and not r.ready and time.time() >= r.stalled_until:
                r.ready, r.ready_since = True, time.time()
                log_msg = f"router: {r.url} ready"
                turned_ready = True
            elif not ok and r.ready and (answered or r.bad_polls >= 2):
                r.ready = False
                r.blocks.clear()             # a copy that went down may come back cold: its old prefixes must not win
                r.homes.clear()
                log_msg = f"router: {r.url} down ({why})"
            self._all_ready()
            is_ready = r.ready
            cb = getattr(self, "on_ready", None) if (turned_ready and not is_stock) else None
        if log_msg:
            say(log_msg)
        if turned_ready:
            info_mode = None
            try:
                conn, x = open_url(r.url + "/info", connect_s=min(self.connect_timeout, 3), read_s=5)
                info_mode = json.loads(x.read()).get("mode") if x.status == 200 else None
                conn.close()
            except (OSError, ValueError, http.client.HTTPException):
                info_mode = None            # /info gives no mode (a bare engine): the router's --modes, if any
            with self.lock:
                r.mode = info_mode or r.static_mode
            if cb is not None:
                cb()
        if worldstate is not None:
            self._observe(worldstate.observe_replica, r.url, "awake" if is_ready else "cold", time.time(),
                          src="router " + rpath)
        if not is_ready:
            with self.lock:
                r.load = None
            return
        try:
            hdrs = {"Authorization": f"Bearer {self.key}"} if self.key else {}
            if os.environ.get("SERVE_METRICS_KEY"):      # the operator key (the supervisor mints one): the front's gate
                hdrs[METRICS_KEY_HEADER] = os.environ["SERVE_METRICS_KEY"]
            conn, x = open_url(r.url + "/metrics", headers=hdrs,
                               connect_s=min(self.connect_timeout, 3), read_s=3)
            text = x.read().decode("utf-8", "replace")
            conn.close()
            parsed_load = scale.parse_metrics(text) if x.status == 200 else None
            with self.lock:
                r.load = parsed_load
            if x.status == 200 and worldstate is not None:
                self._observe(worldstate.from_metrics, r.url, text, time.time())
        except (OSError, ValueError, http.client.HTTPException):
            with self.lock:
                r.load = None

    def _all_ready(self) -> None:
        if self.reps and all(r.ready for r in self.reps):
            self.all_ready_since = self.all_ready_since or time.time()
        else:
            self.all_ready_since = None

    def need_ready(self) -> int:
        # 'all' = every SERVING replica: a held (weight-0) one is excluded from both sides of is_ready (review item B),
        # so holding one replica never fails the whole fleet's /ready
        return sum(r.weight > 0 for r in self.reps) if self.ready_min == "all" else int(self.ready_min)

    def is_ready(self) -> bool:
        with self.lock:
            n = sum(r.ready and r.weight > 0 for r in self.reps)    # a held (weight-0) replica is not serving ([R3])
            takers = sum(r.ready and r.weight > 0 and r.role != "prefill" for r in self.reps)
            need = self.need_ready()
            total = len(self.reps)
            draining = self.draining
            polled = self.polled
        return not draining and polled and takers >= 1 and n >= min(need, max(1, total))

    def poll_once(self) -> None:
        """Every server checked in parallel: one slow answer delays no other server's check."""
        if self.dns:
            self.set_members(self.resolve())
        with self.lock:
            targets = list(self.reps) + list(self.stock_reps)
        th = [threading.Thread(target=self.check, args=(r,), daemon=True) for r in targets]
        [t.start() for t in th]
        [t.join() for t in th]
        self.stall_check()
        with self.lock:
            self.polled = True
        if self.world_path and worldstate is not None:
            with self.world_lock:
                snap = json.loads(json.dumps(self.world))
            try:
                worldstate.save(snap, self.world_path)
            except OSError as e:
                say(f"router: worldstate not saved ({e.__class__.__name__}); readers fall back to stock as it ages")

    def _observe(self, fn, *args, **kw) -> None:
        """Record one observation under the world lock; a writer error never takes a poll down."""
        if self.world is None:
            return
        try:
            with self.world_lock:
                fn(self.world, *args, **kw)
        except ValueError as e:
            say(f"router: worldstate write skipped ({e})")

    def stall_check(self) -> None:
        """A server with open streams and no upstream byte for stall_s is hung (a stuck engine still answers
        /health 200): take it out for 2 x stall_s and cut its streams so their clients get StreamCut, not a 600 s wait."""
        stall_s = getattr(self, "stall_s", 0.0)
        if not (isinstance(stall_s, (int, float)) and not isinstance(stall_s, bool) and 0.0 < stall_s < float("inf")):
            return
        now = time.time()
        with self.lock:
            targets = list(self.reps) + list(self.stock_reps)
        for r in targets:
            with self.lock:
                idle = now - r.progress_t
                if not (now >= r.stalled_until and r.streams and idle > stall_s):
                    continue
                r.ready, r.stalled_until, r.stalls = False, now + 2 * stall_s, r.stalls + 1
                r.blocks.clear()
                r.homes.clear()
                conns = list(r.streams)
                self._all_ready()
            say(f"router: {r.url} down (stalled: {len(conns)} open streams, no byte for {idle:.0f}s)")
            for c in conns:
                sock = getattr(c, "sock", None)
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass

    def _wait_poll(self, stop: threading.Event, every: float) -> None:
        deadline = time.monotonic() + max(0.0, float(every))
        while not stop.is_set() and not self._wake.is_set():
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            self._wake.wait(min(rem, 0.2))

    def poll(self, stop: threading.Event, every: float = 2.0) -> None:
        while not stop.is_set():
            self._wake.clear()
            self.poll_once()
            with self.lock:
                self.capture_expire()
            self._wait_poll(stop, every)

    def load(self) -> dict:
        """The autoscale input: running + waiting over the ready serving servers (+ requests waiting here for one)."""
        with self.lock:
            live = [r for r in self.reps if r.ready and r.weight > 0 and r.role != "prefill"]
            tot = sum(r.load if r.load is not None else r.open for r in live) + self.pending
            out = {"total": tot, "servers": len(self.reps), "servers_ready": len(live),
                   "source": "engine /metrics" if live and all(r.load is not None for r in live) else
                             ("router open counts" if live else "none ready")}
            per_server, max_open, lo, hi = self.per_server, self.max_open_per_replica, self.lo, self.hi
        if per_server:
            eff_per = min(per_server, max_open) if max_open > 0 else per_server
            out |= {"per_server_users": eff_per,
                    "desired": scale.desired(tot, eff_per, lo, hi or 10**6,
                                             current=out["servers_ready"] or None)}
        return out

    def pd_mode(self) -> bool:
        with self.lock:
            return any(r.role == "prefill" for r in self.reps)

    def set_role(self, url: str, role: str) -> bool:
        """A live role change (no restart): False for an unknown url or role."""
        if not isinstance(url, str) or not isinstance(role, str) or role not in ROLES:
            return False
        with self.lock:
            r = next((x for x in self.reps if x.url == url.rstrip("/")), None)
            if r is None:
                return False
            if (r.role == "prefill") != (role == "prefill"):
                r.homes.clear()
            r.role = role
        return True

    def apply_roles(self, roles: dict) -> tuple[int, dict]:
        """Atomically validate and apply an unsupervised P/D role map under self.lock (no partial updates, no TOCTOU)."""
        if not isinstance(roles, dict) or not roles or \
                not all(isinstance(u, str) and isinstance(v, str) and v in ROLES for u, v in roles.items()):
            return 400, {"error": f'body: {{"roles": {{"<url>": one of {list(ROLES)}}}}}'}
        norm: dict[str, str] = {}
        for u, v in roles.items():
            k = u.rstrip("/")
            if k in norm and norm[k] != v:
                return 400, {"error": f"conflicting roles for {k}"}
            norm[k] = v
        with self.lock:
            known = {x.url: x for x in self.reps}
            bad = [u for u in roles if u.rstrip("/") not in known]
            if bad:
                return 404, {"error": f"no replica {bad}"}
            new = {x.url: x.role for x in self.reps}
            new.update(norm)
            if not any(known[u].ready and v != "prefill" and self.weights.get(u, known[u].weight) > 0.0
                       for u, v in new.items()):
                return 409, {"error": "this role map leaves no ready decode / mixed replica: client "
                                      "requests would all wait"}
            for u, v in norm.items():
                if (known[u].role == "prefill") != (v == "prefill"):
                    known[u].homes.clear()
                known[u].role = v
            return 200, {"roles": {x.url: x.role for x in self.reps},
                         "pd_mode": any(x.role == "prefill" for x in self.reps)}

    def _refresh_homes(self, pool: list[Replica], now: float, is_stock: bool, mark_active: bool) -> None:
        """Expire stale homes by TTL and reset homes (keeping warm prefix blocks) after a full pool idle gap."""
        idle_since = self._stock_idle_since if is_stock else self._idle_since
        if (self.home_idle_reset_s > 0 and idle_since is not None
                and all(x.open == 0 for x in pool)
                and now - idle_since >= self.home_idle_reset_s):
            for x in pool:
                x.homes.clear()
            idle_since = None
        if mark_active:
            idle_since = None
        if is_stock:
            self._stock_idle_since = idle_since
        else:
            self._idle_since = idle_since
        if self.home_ttl_s > 0:
            for x in pool:
                x.prune_homes(now, self.home_ttl_s)

    def _pick_least_homes(self, live: list[Replica], pool: list[Replica], keys: list[str],
                          key: tuple, k: int, peers: list[Replica] | None = None) -> Replica:
        """Sticky home placement with skew guards: an active prefix hit stays on its highest-scoring live replica
        within open <= min(open) + balance (or any live replica when balance <= 0); an unassigned/stale block hit
        (after TTL expiry or idle-cohort reset) with score < DEFAULT_STALE_KEEP_BLOCKS is accepted only when that
        replica is within +1 of min(homes) and min(open), otherwise it falls back to least-homes placement and drops
        the stale block key on non-owners. Deep warm matches (score >= DEFAULT_STALE_KEEP_BLOCKS) stay sticky on best
        within the balance cap instead of spilling cold."""
        now = self._clock()
        self._refresh_homes(pool, now, is_stock=(pool is self.stock_reps), mark_active=True)
        home_peers = pool if peers is None else peers
        home_key = keys[self.min_match - 1] if self.min_match > 0 and len(keys) >= self.min_match else None
        low_open = min(x.open for x in live)
        hit_cand = [x for x in live if x.open <= low_open + self.balance] if self.balance > 0 else live
        best = max(hit_cand, key=lambda x: (x.score(keys), -x.open))
        sc_best = best.score(keys)
        take_hit = bool(keys and sc_best >= self.min_match)
        spilled_stale = False
        if (
            take_hit
            and self.balance > 0
            and home_key is not None
            and home_key not in best.homes
            and sc_best < DEFAULT_STALE_KEEP_BLOCKS
        ):
            low_homes = min(len(x.homes) for x in live)
            if len(best.homes) > low_homes + 1 or best.open > low_open + 1:
                take_hit = False
                spilled_stale = True
        if take_hit:
            r = best
            r.by_score += 1
        else:
            miss_cand = [x for x in live if x.open <= low_open + 1]
            low = min((len(x.homes), x.open) for x in miss_cand)
            fresh = (None,) + key
            start = self.rr.get(fresh, 0) % len(live)
            offset = (start - k) % len(live)
            step, r = next(
                (i, x) for i, x in enumerate(live[offset:] + live[:offset])
                if (len(x.homes), x.open) == low
            )
            self.rr[fresh] = start + step + 1
            r.by_rotation += 1
            if spilled_stale and home_key is not None:
                for x in home_peers:
                    if x is not r and home_key not in x.homes:
                        x.blocks.pop(home_key, None)
        r.matched += r.score(keys)
        r.remember(keys)
        if home_key is not None:
            for x in home_peers:
                if x is not r:
                    x.homes.pop(home_key, None)
            r.remember_home(home_key, now)
        return r

    def _pick_least_homes_work(self, live: list[Replica], pool: list[Replica], keys: list[str],
                               key: tuple, k: int, prompt_chars: int,
                               peers: list[Replica] | None = None) -> tuple[Replica, int]:
        """Sticky home placement with skew guards and HoL-aware cold placement: an active prefix hit stays on its
        highest-scoring live replica within open <= min(open) + balance (or any live replica when balance <= 0);
        an unassigned/stale block hit (after TTL expiry or idle-cohort reset) with score < DEFAULT_STALE_KEEP_BLOCKS
        is accepted only when that replica is within +1 of min(homes) and min(open), otherwise it spills to a non-best
        balanced peer and drops the stale block key on non-owners. Deep warm matches (score >= DEFAULT_STALE_KEEP_BLOCKS)
        stay sticky on best within the balance cap instead of spilling cold. Cold placements minimize
        (open_prefill + work_open_weight * open, open, len(homes)) with fresh-key rotation on ties, and track uncached
        prefill chars in open_prefill until TTFT."""
        now = self._clock()
        self._refresh_homes(pool, now, is_stock=(pool is self.stock_reps), mark_active=True)
        home_peers = pool if peers is None else peers
        eff_min = max(1, self.min_match)
        home_key = keys[self.min_match - 1] if self.min_match > 0 and len(keys) >= self.min_match else None
        low_open = min(x.open for x in live)
        hit_cand = [x for x in live if x.open <= low_open + self.balance] if self.balance > 0 else live
        best = max(hit_cand, key=lambda x: (x.score(keys), -x.open))
        sc_best = best.score(keys)
        take_hit = bool(keys and sc_best >= eff_min)
        spilled_stale = False
        if (
            take_hit
            and self.balance > 0
            and home_key is not None
            and home_key not in best.homes
            and sc_best < DEFAULT_STALE_KEEP_BLOCKS
        ):
            low_homes = min(len(x.homes) for x in live)
            if len(best.homes) > low_homes + 1 or best.open > low_open + 1:
                take_hit = False
                spilled_stale = True
        if take_hit:
            r = best
            sc_r = sc_best
            r.by_score += 1
        else:
            low_homes = min(len(x.homes) for x in live)
            if spilled_stale:
                cold_cand = [
                    x for x in live
                    if x is not best and len(x.homes) <= low_homes + 1 and x.open <= low_open + 1
                ] or [x for x in live if x is not best] or live
            elif self.balance > 0:
                cold_cand = [
                    x for x in hit_cand
                    if not (len(x.homes) > low_homes + 1 and x.open > low_open + 1)
                ] or hit_cand
            else:
                cold_cand = hit_cand
            cold_key = lambda x: (x.open_prefill + self.work_open_weight * x.open, x.open, len(x.homes))
            low_cost = min(cold_key(x) for x in cold_cand)
            cold_ids = {id(x) for x in cold_cand}
            fresh = (None,) + key
            start = self.rr.get(fresh, 0) % len(live)
            offset = (start - k) % len(live)
            step, r = next(
                (i, x) for i, x in enumerate(live[offset:] + live[:offset])
                if id(x) in cold_ids and cold_key(x) == low_cost
            )
            self.rr[fresh] = start + step + 1
            sc_r = r.score(keys)
            r.by_work += 1
            if spilled_stale and home_key is not None:
                for x in home_peers:
                    if x is not r and home_key not in x.homes:
                        x.blocks.pop(home_key, None)
        matched_chars = sc_r * self.block if sc_r >= eff_min else 0
        work = max(0, prompt_chars - matched_chars)
        r.open_prefill += work
        r.matched += sc_r
        r.remember(keys)
        if home_key is not None:
            for x in home_peers:
                if x is not r:
                    x.homes.pop(home_key, None)
            r.remember_home(home_key, now)
        return r, work

    def observe_transfer(self, sender, receiver, delivered_B, elapsed_s, inflight_B, measured_at):
        """Sender completion hook. Use wire bytes and elapsed delivery time, never request latency."""
        if type(delivered_B) is not int or delivered_B <= 0 or type(inflight_B) is not int or inflight_B < 0:
            raise ValueError("invalid transfer bytes")
        if type(elapsed_s) not in (float, int) or not math.isfinite(elapsed_s) or elapsed_s <= 0:
            raise ValueError("invalid transfer duration")
        if worldstate is not None:
            self._observe(worldstate.observe_link, sender, receiver, delivered_B / elapsed_s,
                          inflight_B, measured_at, src="sender.completion")

    def _world_decode(self, live, body):
        """Decode is chosen first. Only use a hint if the prefill origin is unambiguous."""
        if (worldstate is None or self.world_transfer_bytes is None or not isinstance(body, dict)
                or "kv_transfer_params" in body
                or (body.get("messages") is None and body.get("prompt") is None)
                or any(x.role != "decode" for x in live)):
            return live[0]
        sources = [x for x in self.reps if x.role == "prefill" and x.ready and x.weight > 0]
        if len(sources) != 1 or (self.max_open_per_replica and sources[0].open >= self.max_open_per_replica):
            return live[0]
        with self.world_lock:
            costs = worldstate.transfer_times(self.world, sources[0].url, (x.url for x in live),
                                              self.world_transfer_bytes, time.time())
        return live[0] if costs is None else min(live, key=lambda x: costs[x.url])

    def pick_with_work(self, body: dict | None, exclude=(),
                       role: str | None = None) -> tuple[Replica | None, list[str], tuple | None, int]:
        """role None = a client request: any replica but a prefill-only one (in P/D mode); role "prefill" = the first
        leg of a P/D request. Captures (url, member_gen, boot) under self.lock so an in-flight create binds to the
        replica generation that accepted it, even if a reboot happens before its response arrives. Returns the
        estimated uncached prefill chars added to r.open_prefill (0 except for policy in ("prefix-work", "least-homes-work"))."""
        key_policies = ("prefix", "prefix-work", "least-homes", "least-homes-work", "mode-affinity")
        with self.lock:
            pre_policy = self.policy
        has_keys = pre_policy in key_policies
        ptext = prompt_text(body or {}) if has_keys else ""
        keys = block_keys(ptext, self.block) if has_keys else []
        pchars = len(ptext)
        with self.lock:
            if self.policy in key_policies and not has_keys:
                ptext = prompt_text(body or {})
                keys = block_keys(ptext, self.block)
                pchars = len(ptext)
            live = [r for r in self.reps if r.ready and r not in exclude and r.weight > 0   # weight 0 = held / drained
                    and (r.role == role if role else r.role != "prefill")]
            if not live:
                return None, keys, None, 0
            # T3-b [R1]: a partial-weight replica (canary / ramp) is eligible on its `weight` fraction of picks. Filtered
            # BEFORE the rotation (its own counter keys on the eligible set: a rotation keyed on every live replica runs
            # in lockstep with the eligibility counter and hands a w = 0.5 replica every eligible pick) and before either
            # policy. If only partial-weight replicas are live they serve: a weight never fails a request.
            if self.max_open_per_replica > 0:
                under = [x for x in live if x.open < self.max_open_per_replica]
                if not under:
                    return None, keys, None, -1   # all live replicas at cap: return 429 without burning credit
                if not any(x.weight >= 1 for x in live):
                    live = under                  # all-partial fleet: weight never causes a 429 while capacity exists
            if any(x.weight < 1 for x in live):
                live = [x for x in live if x.weight >= 1 or x.take()] or live
            if self.max_open_per_replica > 0:
                under = [x for x in live if x.open < self.max_open_per_replica]
                if not under:
                    return None, keys, None, -1   # full-weight replicas at cap; canary keeps its weight share
                live = under
            key = tuple(x.url for x in live)
            k = self.rr.get(key, 0) % len(live)
            self.rr[key] = k + 1
            live = live[k:] + live[:k]          # ties rotate: no server wins every tie (e.g. one just back)
            work = 0
            if self.policy == "round-robin":
                r = self._world_decode(live, body) if role is None and not exclude else live[0]
            elif self.policy == "mode-affinity" and (exclude or not body or not ("prompt" in body or "messages" in body)):
                r = min(live, key=lambda x: x.open)  # no prompt (a GET, /reset_prefix_cache) or a retry: not counted
            elif self.policy == "mode-affinity":       # split fleet: per-replica modes (affinity.py)
                r, why = affinity.choose(live, keys, self.seen, overflow=self.overflow, balance=self.balance)
                self.why[why] = self.why.get(why, 0) + 1
                r.matched += r.score(keys)
                r.remember(keys)
            elif self.policy == "prefix-work":
                low = min(x.open for x in live)
                cand = [x for x in live if x.open <= low + self.balance]

                def work_cost(x: Replica):
                    sc = x.score(keys)
                    eff_sc = sc if sc >= self.min_match else 0
                    unc = max(0, pchars - eff_sc * self.block)
                    return (x.open_prefill + unc + self.work_open_weight * x.open, -eff_sc, x.open)

                r = min(cand, key=work_cost)
                sc_r = r.score(keys)
                matched_chars = sc_r * self.block if sc_r >= self.min_match else 0
                work = max(0, pchars - matched_chars)
                r.open_prefill += work
                r.by_work += 1
                r.matched += sc_r
                r.remember(keys)
            elif self.policy == "least-homes":
                peers = [x for x in self.reps if (x.role == role if role else x.role != "prefill")]
                r = self._pick_least_homes(live, self.reps, keys, key, k, peers=peers)
            elif self.policy == "least-homes-work":
                peers = [x for x in self.reps if (x.role == role if role else x.role != "prefill")]
                r, work = self._pick_least_homes_work(live, self.reps, keys, key, k, pchars, peers=peers)
            else:
                low = min(x.open for x in live)
                cand = [x for x in live if x.open <= low + self.balance]
                best = max(cand, key=lambda x: (x.score(keys), -x.open))   # max keeps the first of equals
                if best.score(keys) >= self.min_match:
                    r = best                     # a real shared history (e.g. the conversation's earlier turn)
                    r.by_score += 1
                else:                            # a shared opening block alone (unique prompts) must not pile up
                    # Sticky turns must not skip slots for new conversations.
                    # Preserve the ordinary rotation for equal prefix scores.
                    fresh = (None,) + key
                    start = self.rr.get(fresh, 0) % len(live)
                    offset = (start - k) % len(live)
                    step, r = next((i, x) for i, x in enumerate(live[offset:] + live[:offset]) if x.open == low)
                    self.rr[fresh] = start + step + 1
                    r.by_rotation += 1
                r.matched += r.score(keys)
                r.remember(keys)
            r.open += 1
            r.requests += 1
            owner = (r.url, r.member_gen, r.boot)
            if self.debug_picks:
                say(f"router: pick {r.url} rr {k}/{len(live)} open {r.open}")
            return r, keys, owner, work

    def pick_with_owner(self, body: dict | None, exclude=(),
                        role: str | None = None) -> tuple[Replica | None, list[str], tuple | None]:
        r, keys, owner, _ = self.pick_with_work(body, exclude=exclude, role=role)
        return r, keys, owner

    def pick(self, body: dict | None, exclude=(), role: str | None = None) -> tuple[Replica | None, list[str]]:
        r, keys, _ = self.pick_with_owner(body, exclude=exclude, role=role)
        return r, keys

    def pick_stock(self, body: dict | None, exclude=()) -> tuple[Replica | None, list[str], tuple | None, int]:
        """Pick ONLY from the stock pool (never primary replicas)."""
        stock_key_policies = ("prefix", "prefix-work", "least-homes", "least-homes-work")
        with self.lock:
            pre_policy = self.policy
        has_keys = pre_policy in stock_key_policies
        ptext = prompt_text(body or {}) if has_keys else ""
        keys = block_keys(ptext, self.block) if has_keys else []
        pchars = len(ptext)
        with self.lock:
            if self.policy in stock_key_policies and not has_keys:
                ptext = prompt_text(body or {})
                keys = block_keys(ptext, self.block)
                pchars = len(ptext)
            live = [r for r in self.stock_reps if r.ready and r not in exclude and r.weight > 0]
            if not live:
                return None, keys, None, 0
            if self.max_open_per_replica > 0:
                under = [x for x in live if x.open < self.max_open_per_replica]
                if not under:
                    return None, keys, None, -1
                live = under
            key = ("stock",) + tuple(x.url for x in live)
            k = self.rr.get(key, 0) % len(live)
            self.rr[key] = k + 1
            live = live[k:] + live[:k]
            work = 0
            if self.policy == "prefix-work":
                low = min(x.open for x in live)
                cand = [x for x in live if x.open <= low + self.balance]

                def work_cost(x: Replica):
                    sc = x.score(keys)
                    eff_sc = sc if sc >= self.min_match else 0
                    unc = max(0, pchars - eff_sc * self.block)
                    return (x.open_prefill + unc + self.work_open_weight * x.open, -eff_sc, x.open)

                r = min(cand, key=work_cost)
                sc_r = r.score(keys)
                matched_chars = sc_r * self.block if sc_r >= self.min_match else 0
                work = max(0, pchars - matched_chars)
                r.open_prefill += work
                r.by_work += 1
                r.matched += sc_r
                r.remember(keys)
            elif self.policy == "least-homes":
                r = self._pick_least_homes(live, self.stock_reps, keys, key, k)
            elif self.policy == "least-homes-work":
                r, work = self._pick_least_homes_work(live, self.stock_reps, keys, key, k, pchars)
            elif self.policy == "prefix":
                low = min(x.open for x in live)
                cand = [x for x in live if x.open <= low + self.balance]
                best = max(cand, key=lambda x: (x.score(keys), -x.open))
                if best.score(keys) >= self.min_match:
                    r = best
                    r.by_score += 1
                else:
                    fresh = (None,) + key
                    start = self.rr.get(fresh, 0) % len(live)
                    offset = (start - k) % len(live)
                    step, r = next((i, x) for i, x in enumerate(live[offset:] + live[:offset]) if x.open == low)
                    self.rr[fresh] = start + step + 1
                    r.by_rotation += 1
                r.matched += r.score(keys)
                r.remember(keys)
            else:
                r = live[0]
            r.open += 1
            r.requests += 1
            owner = (r.url, r.member_gen, r.boot)
            if self.debug_picks:
                say(f"router: pick-stock {r.url} rr {k}/{len(live)} open {r.open}")
            return r, keys, owner, work

    def down(self, r: Replica, why: str = "refused the request") -> None:
        """A request it refused (connect error, 503): no new request goes there until its /ready answers 200 again."""
        with self.lock:
            r.refused_connects += 1
            if r.ready:
                say(f"router: {r.url} down ({why})")
            r.ready = False
            r.blocks.clear()
            r.homes.clear()
            self._all_ready()

    def vjob_put(self, jid: str, owner: tuple) -> None:
        url, member_gen, boot = owner
        with self.lock:
            self.vjobs[jid] = (url, member_gen, boot, time.time())
            self.vjobs.move_to_end(jid)
            while len(self.vjobs) > self.vjob_max:
                self.vjobs.popitem(last=False)

    def vjob_acquire(self, jid: str):
        """Resolve `jid` to its owning (url, member_gen, boot) replica and increment open under self.lock.
        Returns (replica, 0, None, None) on match, else (None, status, err_type, message)."""
        with self.lock:
            got = self.vjobs.get(jid)
            if got is not None and time.time() - got[3] > self.vjob_ttl_s:
                del self.vjobs[jid]
                got = None
            if got is None:
                return None, 404, "NotFound", (
                    "video job unknown to this router: expired, or created through another router or before "
                    "this router restarted (a routed video deployment runs ONE router)")
            url, member_gen, boot, _ = got
            r = next((x for x in self.reps
                      if x.url == url and x.member_gen == member_gen and x.boot == boot), None)
            if r is None:
                return None, 503, "ServiceUnavailable", (
                    "the video job's server left this router or restarted (drained, rolled, rebooted or removed): "
                    "the job is gone with it; create it again")
            r.open += 1
            self.open += 1
            return r, 0, None, None

    def prefill_done(self, r: Replica, work: int) -> None:
        """Release a request's estimated prefill chars once the replica emits its first byte (TTFT)."""
        if work <= 0:
            return
        with self.lock:
            r.open_prefill = max(0, r.open_prefill - work)

    def touch_home(self, r: Replica, home_key: str | None) -> None:
        """Refresh a live home key's TTL timestamp without changing done()'s 1-arg call signature."""
        if home_key is None:
            return
        with self.lock:
            if home_key in r.homes:
                r.remember_home(home_key, self._clock())

    def done(self, r: Replica, home_key: str | None = None) -> None:
        with self.lock:
            r.open -= 1
            now = self._clock()
            if home_key is not None and home_key in r.homes:
                r.remember_home(home_key, now)
            if r in self.reps:
                if all(x.open == 0 for x in self.reps):
                    self._idle_since = now
            elif r in self.stock_reps:
                if all(x.open == 0 for x in self.stock_reps):
                    self._stock_idle_since = now
            drained = r.open <= 0 and r not in self.reps and r not in self.stock_reps
        if drained:
            cb = getattr(self, "on_drained", None)
            if cb is not None:
                cb()

    def outcome(self, r: Replica, ttft_ms, ok: bool) -> None:
        with self.lock:
            r.outcomes.append((time.time(), ttft_ms, bool(ok)))

    def window(self, since: float) -> dict:
        """T3-b: per replica, the relayed requests that ENDED since `since`: n, errors, TTFT p99 (ms), plus the fleet's.
        The wave's canary / ramp / SLO checks read it (POST /router/window, loopback)."""
        since = _req_finite_float(since, "since")
        def summ(rows):
            tt = sorted(x[1] for x in rows if x[1] is not None)
            return {"n": len(rows), "errors": sum(1 for x in rows if not x[2]),
                    "ttft_p99_ms": round(tt[min(len(tt) - 1, int(0.99 * len(tt)))], 1) if tt else None}
        with self.lock:
            per = {r.url: [x for x in r.outcomes if x[0] >= since] for r in self.reps}
        return {"since": since, "replicas": {u: summ(v) for u, v in per.items()},
                "fleet": summ([x for v in per.values() for x in v])}

    def capture_set(self, on: bool, k: int = 32, clear: bool = False, renew: bool = False,
                    lease_s: float = CAPTURE_LEASE_S) -> dict:
        """on: append the next client POST bodies (the last k kept). off: FREEZE the ring (the wave's floor and every
        step-4 compare replay the SAME k bodies). clear: drop it (the wave's end). renew: extend the lease only.
        Every call but clear (re)starts a lease of lease_s (capped at CAPTURE_LEASE_MAX_S): unrenewed, the ring is
        DROPPED by the poll loop, so a stopped wave does not retain client prompts in memory."""
        k = _req_int(k, "k", 1)
        lease_s = _req_finite_float(lease_s, "lease_s")
        lease = min(max(lease_s, 1.0), CAPTURE_LEASE_MAX_S)
        with self.lock:
            self.capture_expire()
            if clear:
                self.capture, self.capture_on, self.capture_until = None, False, None
            elif renew:
                if self.capture is not None:
                    self.capture_until = time.time() + lease
            elif on:
                if self.capture is None or self.capture.maxlen != k:
                    self.capture = deque(self.capture or (), maxlen=k)
                self.capture_on, self.capture_until = True, time.time() + lease
            else:
                self.capture_on = False
                if self.capture is not None:
                    self.capture_until = time.time() + lease
            frozen = self.capture is not None and not self.capture_on
            doc = {"on": self.capture_on, "n": len(self.capture or ()), "frozen": frozen,
                   "lease_left_s": None if self.capture_until is None else round(self.capture_until - time.time(), 1)}
            if frozen:                 # the frozen ring's name, BEFORE any compare is read (prereg addendum 2)
                doc["bodies_sha"] = bodies_sha(raw for _, raw in self.capture)
            return doc

    def capture_expire(self, now: float | None = None) -> bool:
        """drop the ring once its lease ran out (caller holds the lock, or the poll loop: takes it)"""
        cur = time.time() if now is None else now
        if self.capture is None or self.capture_until is None or cur < self.capture_until:
            return False
        self.capture, self.capture_on, self.capture_until = None, False, None
        return True

    def shadow(self, url_a: str, url_b: str, k: int, conc: int = 8, max_tokens: int = 64, max_s: float = 300.0,
               early_n: int | None = None):
        """T3-b: replay the last k captured bodies GREEDY (temperature 0, max_tokens capped, not streamed) on two servers
        at concurrency `conc`, under a wall bound. Returns (code, doc): mismatches + per-pair sha / token counts, NEVER
        content. 409 if fewer than k bodies are captured (never a compare on fewer); 504 past max_s; 502 if a replay
        request fails (a failed replay is not a match).
        Early floor: each pair also carries i (its capture-order index) and d = the first token position
        where the two outputs differ (None = identical), computed HERE from the engines' own sampled tokens (logprobs);
        only the integer leaves the router. A pair whose tokens are unavailable gets d 0 (fail closed: it counts as early).
        bodies_sha = sha256 over the k replayed bodies in order: names the prompt set without its content. With early_n,
        early_mismatches = #pairs with d < early_n."""
        import hashlib
        from concurrent.futures import ThreadPoolExecutor, wait
        if not isinstance(url_a, str) or not isinstance(url_b, str):
            raise ValueError("url_a and url_b must be strings")
        k = _req_int(k, "k", 1)
        conc = _req_int(conc, "conc", 1)
        max_tokens = _req_int(max_tokens, "max_tokens", 1)
        max_s = _req_finite_float(max_s, "max_s", pos=True)
        if max_s > threading.TIMEOUT_MAX:
            raise ValueError(f"max_s must be <= {threading.TIMEOUT_MAX}")
        if early_n is not None:
            early_n = _req_int(early_n, "early_n", 0)
        with self.lock:
            self.capture_expire()
            bodies = list(self.capture or ())[-k:]
            by_url = {r.url: r for r in self.reps}
        if url_a not in by_url or url_b not in by_url:      # a replay goes ONLY to a member server (never a free URL)
            return 400, {"error": "url_a / url_b must be member servers"}
        if len(bodies) < k:
            return 409, {"error": f"{len(bodies)} captured bodies < k {k}: no compare on fewer"}

        def one(r, dest, raw):
            b = json.loads(raw)
            b["temperature"], b["stream"] = 0, False
            b.pop("stream_options", None)
            b["max_tokens"] = min(int(b.get("max_tokens") or max_tokens), int(max_tokens))
            b.pop("max_completion_tokens", None)
            chat = dest.endswith("/chat/completions")
            if chat:                          # the sampled tokens, for d (no alternatives: top_logprobs 0)
                b["logprobs"], b["top_logprobs"] = True, 0
            else:
                b["logprobs"] = 0
            conn, x = open_url(r.url + dest, "POST", json.dumps(b).encode(), {"Content-Type": "application/json"},
                               connect_s=self.connect_timeout, read_s=max_s)
            try:
                d = x.read()
                if x.status != 200:
                    raise RuntimeError(f"replay answered {x.status}")
            finally:
                conn.close()
            doc = json.loads(d)
            ch = (doc.get("choices") or [{}])[0]
            text = ch.get("text") if "text" in ch else (ch.get("message") or {}).get("content")
            lp = ch.get("logprobs") or {}
            toks = [c.get("token") for c in lp["content"]] if isinstance(lp.get("content"), list) else lp.get("tokens")
            return (hashlib.sha256((text or "").encode()).hexdigest()[:16],
                    (doc.get("usage") or {}).get("completion_tokens"), toks if isinstance(toks, list) else None)
        t0 = time.time()
        ex = ThreadPoolExecutor(max(1, int(conc)))     # NOT a with-block: its exit would wait on running replays
        try:
            futs = [(ex.submit(one, by_url[url_a], d, raw), ex.submit(one, by_url[url_b], d, raw)) for d, raw in bodies]
            done, pending = wait([f for pair in futs for f in pair], timeout=max_s)
        finally:
            ex.shutdown(wait=False, cancel_futures=True)   # T3-b review item 2: the 504 is answered AT the wall bound;
        if pending:                                    # replays already running finish in the background, dropped
            return 504, {"error": f"shadow past its wall bound {max_s} s", "elapsed_s": round(time.time() - t0, 1)}
        pairs, bad = [], 0
        for i, (fa, fb) in enumerate(futs):
            try:
                (sa, na, ta), (sb, nb, tb) = fa.result(), fb.result()
            except Exception as e:            # a failed replay request: the compare can't pass on it
                return 502, {"error": f"a replay request failed: {type(e).__name__}: {e}"[:300]}
            eq = sa == sb
            bad += 0 if eq else 1
            pairs.append({"i": i, "equal": eq, "n_tokens": [na, nb], "sha": [sa, sb], "d": first_divergence(eq, ta, tb)})
        doc = {"k": len(pairs), "mismatches": bad, "conc": int(conc), "max_tokens": int(max_tokens),
               "elapsed_s": round(time.time() - t0, 1), "pairs": pairs,
               "bodies_sha": bodies_sha(raw for _, raw in bodies)}
        if early_n is not None:
            doc["early_n"] = int(early_n)
            doc["early_mismatches"] = sum(1 for p in pairs if p["d"] is not None and p["d"] < int(early_n))
        return 200, doc

    def keep_weights(self, urls) -> list:
        """T3-b review item 1: forget the recorded weight of every url NOT in `urls` (the supervisor's servers, any
        state). A restart can land on a new port pair; without this, the old url's weight 0 would outlive its server
        and a LATER server on that url would join held with no step. Returns the urls dropped."""
        keep = {u.rstrip("/") for u in urls}
        with self.lock:
            gone = [u for u in self.weights if u not in keep]
            for u in gone:
                del self.weights[u]
        return gone

    def set_weight(self, url: str, weight: float) -> bool:
        """T3-b: a url's router weight in [0, 1] (the supervisor's promote / roll / rollback). It is RECORDED per url
        and kept across membership changes (set it BEFORE a rolled server rejoins). Returns True if the url is a
        member now, False if it is recorded for when it joins."""
        if isinstance(weight, bool):
            raise ValueError(f"weight {weight!r} must be a number in [0, 1], not bool")
        try:
            w = float(weight)
        except (TypeError, ValueError, OverflowError) as e:
            raise ValueError(f"weight {weight!r} must be a number in [0, 1]") from e
        if not 0.0 <= w <= 1.0:
            raise ValueError(f"weight {w} not in [0, 1]")
        u = url.rstrip("/")
        with self.lock:
            self.weights[u] = w
            for r in self.reps:
                if r.url == u:
                    r.weight, r.credit = w, 0.0
                    return True
        return False

    def stats(self) -> dict:
        with self.lock:
            if self.policy in ("least-homes", "least-homes-work"):
                now = self._clock()
                self._refresh_homes(self.reps, now, is_stock=False, mark_active=False)
                if self.stock_reps:
                    self._refresh_homes(self.stock_reps, now, is_stock=True, mark_active=False)
            reps = list(self.reps)
            stock_reps = list(self.stock_reps)
            n_ready = sum(r.ready and r.weight > 0 for r in reps)
            takers = sum(r.ready and r.weight > 0 and r.role != "prefill" for r in reps)
            need = self.need_ready()
            ready = not self.draining and self.polled and takers >= 1 and n_ready >= min(need, max(1, len(reps)))
            stock_doc = ({
                "routed": self.stock_routed,
                "unavailable": self.stock_unavailable,
                "reasons": dict(self.stock_reasons),
                "ready": sum(r.ready for r in stock_reps),
                "replicas": [{"url": r.url, "ready": r.ready, "requests": r.requests, "open": r.open,
                              "open_prefill": r.open_prefill, "load": r.load,
                              "ready_since": r.ready_since and round(r.ready_since, 3),
                              "not_ready_polls": r.not_ready_polls, "refused_connects": r.refused_connects,
                              "stalls": r.stalls, "homes": len(r.homes)}
                             for r in stock_reps],
            } if stock_reps else None)
            pd_doc = {"mode": any(r.role == "prefill" for r in reps), **self.pd}
            affinity_doc = ({"seen_share": self.seen.share(), "picks": dict(self.why), "overflow": self.overflow}
                            if self.policy == "mode-affinity" else None)
            rep_docs = [{"url": r.url, "role": r.role, "ready": r.ready, "weight": r.weight, "requests": r.requests,
                         "open": r.open, "open_prefill": r.open_prefill, "load": r.load,
                         **({"boot": r.boot} if r.boot else {}),
                         "ready_since": r.ready_since and round(r.ready_since, 3),
                         **({"mode": r.mode} if r.mode else {}),
                         "not_ready_polls": r.not_ready_polls, "refused_connects": r.refused_connects, "stalls": r.stalls,
                         "picks_by_score": r.by_score, "picks_by_rotation": r.by_rotation,
                         "picks_by_work": r.by_work,
                         "prefix_blocks_matched": r.matched, "blocks_known": len(r.blocks),
                         "homes": len(r.homes)} for r in reps]
            doc = {"policy": self.policy, "balance": self.balance, "block_chars": self.block,
                   "work_open_weight": self.work_open_weight, "draining": self.draining,
                   "ready": ready, "ready_min": self.ready_min, "started": round(self.started, 3),
                   "open": self.open, "max_open": self.max_open,
                   "max_open_per_replica": self.max_open_per_replica, "rejected_429": self.rejected_429,
                   "rejected_429_per_replica": self.rejected_429_per_replica,
                   "home_ttl_s": self.home_ttl_s, "home_idle_reset_s": self.home_idle_reset_s,
                   "all_ready_since": self.all_ready_since and round(self.all_ready_since, 3),
                   "time_to_all_ready_s": self.all_ready_since and round(self.all_ready_since - self.started, 2),
                   "truncated_streams": self.truncated_streams, "cut_streams": self.cut_streams,
                "resumed_streams": self.resumed_streams, "resume_failed": self.resume_failed,
                   "video_jobs": {"remembered": len(self.vjobs), "unrecorded": self.vjob_unrecorded},
                   "client_gone": self.client_gone,
                   "pd": pd_doc,
                   "admin_refused": self.admin_refused}
            extra_fn = self.extra
        doc["load"] = self.load()
        if stock_doc is not None:
            doc[STOCK_STATS_KEY] = stock_doc
        if extra_fn:
            doc["autoscale"] = extra_fn()
        if affinity_doc is not None:
            doc["affinity"] = affinity_doc
        doc["replicas"] = rep_docs
        return doc


def make_handler(rt: Router):
    reaper()                                      # the ONE reaper, started before any handler can arm it
    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = IDLE_S          # no byte from the client for IDLE_S (request line, headers, keep-alive idle): closed
        default_request_version = "HTTP/1.1"   # any stdlib error before a version is parsed still gets a status line

        def log_message(self, *a):
            pass

        def handle_one_request(self):
            """HEADER_S per request, the front's form: request 1 from accept, each later one from the FIRST byte of its
            request line; the wait for that byte is IDLE_S's (the handler timeout), so an honest keep-alive idle is
            not cut."""
            if getattr(self, "_hdr_seen", False):
                try:
                    if not self.rfile.peek(1):
                        self.close_connection = True
                        return
                except OSError:
                    self.close_connection = True
                    return
            self._hdr_seen = True
            self._hdr = reaper().arm(self.connection, HEADER_S)
            try:
                super().handle_one_request()
            finally:
                if self._hdr is not None:        # ended before parse_request (EOF, an over-long line): no deadline left
                    reaper().disarm(self._hdr)
                    self._hdr = None

        def parse_request(self):
            """The headers are read here. A HEADER_S fire mid-headers (SHUT_RD) makes the read return short, and a cut
            header block can still parse: a request whose disarm lost the race is NEVER handled, just closed. The
            request line is checked first WITHOUT disarming (the deadline still covers the headers): a line the fire
            cut closes silently, before the stdlib could answer it with a 400."""
            if self._hdr is not None and not reaper().still_live(self._hdr):
                self._hdr = None
                self.close_connection = True
                return False
            if not request_line_ok(self.raw_requestline):   # HTTP/0.9 / malformed: the stdlib would answer headerless
                tok, self._hdr = self._hdr, None
                if tok is not None and not reaper().disarm(tok):
                    self.close_connection = True       # cut by HEADER_S: closed unanswered (FC2), never the 400
                    return False
                refuse_request_line(self)
                return False
            ok = super().parse_request()
            tok, self._hdr = self._hdr, None
            if tok is not None and not reaper().disarm(tok):
                self.close_connection = True
                return False
            return ok

        def send_response(self, code, message=None):
            self._sent = True                    # this request's status line went out
            super().send_response(code, message)

        def _json(self, code, doc, extra=()):
            if getattr(self, "_sent", False):
                # a response for THIS request already started (or finished): never a second one on the connection,
                # which a pooling proxy would hand to the next request; end the connection instead
                self.close_connection = True
                return
            out = json.dumps(doc).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":           # a HEAD answer carries no body (else the client's framing breaks)
                self.wfile.write(out)

        def handle(self):
            """A client that drops an idle keep-alive connection is normal: no traceback in the server log."""
            try:
                super().handle()
            except (ConnectionResetError, BrokenPipeError, TimeoutError):
                pass

        def _fail(self, code: int, message: str, kind: str, extra=()):
            """A request the router could not serve (no server / every server refused / draining): one answer, then
            the connection ENDS (a 'no server' path never keeps a connection whose next request could
            hang or be eaten)."""
            self.close_connection = True
            if code == 503:
                hdrs = [("Retry-After", "5"), ("Connection", "close")]
            elif code == 429:
                hdrs = [("Retry-After", "1"), ("Connection", "close")]
            else:
                hdrs = [("Connection", "close")]
            hdrs.extend(extra)
            self._json(code, {"error": {"message": message, "type": kind, "code": code}}, hdrs)
            self._drain()

        def _refuse(self, code: int, message: str = "not served"):
            """Every refusal closes the connection: a body it did not read must never be parsed as the next request on
            a kept-alive connection (response desync / request smuggling)."""
            self.close_connection = True
            kind = {400: "BadRequest", 401: "AuthenticationError", 403: "Forbidden", 404: "NotFound",
                    405: "MethodNotAllowed", 408: "RequestTimeout", 413: "PayloadTooLarge"}.get(code, "Error")
            self._json(code, {"error": {"message": message, "type": kind, "code": code}}, [("Connection", "close")])
            self._drain()

        def _drain(self):
            """After a refusal: read and drop the body nobody read (common.drain_then_close, the front's rule), so the
            client's send completes and it reads the answer; the connection closes either way. _unread = None when
            the framing is ambiguous (never read), else the bytes of the body still on the socket."""
            drain_then_close(self, getattr(self, "_unread", None))

        def _body(self, n: int):
            """The request body under the client read bounds (common.read_body: IDLE_S between bytes, and all of it by
            BODY_BASE_S + n / BODY_MIN_RATE): the bytes, or None after a 408 + close (a short body is never parsed
            or relayed)."""
            got = read_body(self, n)
            if isinstance(got, str):
                self._unread = None       # part of it was read: what is left is never drained, just closed
                self._refuse(408, f"request body not received in time ({got})")
                return None
            self._unread = 0
            return got

        def _route(self):
            """Every method lands here (method = the request line's own, never a handler's alias): the router's own
            table, else common.client_route (the client allowlist): relayed is ONLY its return value.
            """
            method = self.command
            self._sent = False
            self._unread = None
            te = self.headers.get("Transfer-Encoding")
            n = body_length(self.headers.get_all("Content-Length") or [])
            if te or n < 0:
                return self._refuse(400, "a chunked or malformed request body is not accepted")
            self._unread = n
            if n > 0 and method != "POST":
                return self._refuse(400, "a request body is accepted on POST only")
            if n > MAX_BODY:
                return self._refuse(413, f"request body over {MAX_BODY} bytes")
            canon = canonical_path(self.path)
            if admin_path(self.path):           # engine admin routes (/admin/*, /collective_rpc, vLLM dev) never relay
                with rt.lock:
                    rt.admin_refused += 1
                return self._refuse(404)
            own = ROUTER_OWN.get((method, canon))
            if own is None and canon in ROUTER_OWN_PATHS:
                return self._refuse(405, f"{method} is not served on {canon}")
            if own == "health":
                return self._json(200, {"status": "ok"})
            if own == "ready":
                ok = rt.is_ready()
                return self._json(200 if ok else 503, {"ready": ok})
            if own == "stats":
                if rt.client_api_key and not operator_key_ok(self.headers) and not _client_key_ok(self.headers, rt.client_api_key):
                    return self._fail(401, "missing or wrong API key", "AuthenticationError",
                                      [("WWW-Authenticate", "Bearer")])
                return self._json(200, rt.stats())
            if own == "mode":
                if self.client_address[0] not in ("127.0.0.1", "::1"):
                    return self._refuse(403, "mode switches require a loopback client")
                raw = self._body(n)
                if raw is None:
                    return None
                if rt.on_mode is None:
                    return self._json(404, {"error": "no supervisor: this router does not switch modes"})
                try:
                    want = json.loads(raw or b"{}")
                    if not isinstance(want, (dict, str)):
                        raise ValueError("not an object")
                except ValueError:
                    return self._json(400, {"error": 'body: {"mode": M} or {"modes": {"<gpu>": M}}'})
                code, doc = rt.on_mode(want)
                return self._json(code, doc)
            if own in ("roll", "promote", "rollback", "drain", "capture", "shadow", "window", "reshape", "roles"):
                # T3-b (ROLL-STEP-API C): loopback client, no key (R7), like /router/mode
                if self.client_address[0] not in ("127.0.0.1", "::1"):
                    return self._refuse(403, "the roll step API requires a loopback client")
                raw = self._body(n)
                if raw is None:
                    return None
                try:
                    want = json.loads(raw or b"{}")
                    if not isinstance(want, dict):
                        raise ValueError("not an object")
                except ValueError:
                    return self._json(400, {"error": "body: a JSON object"})
                if own == "roles":           # P/D roles, live: {"roles": {"<url>": "prefill" | "decode" | "mixed"}}
                    roles = want.get("roles")
                    if not isinstance(roles, dict) or not roles or \
                            not all(isinstance(u, str) and isinstance(v, str) and v in ROLES for u, v in roles.items()):
                        return self._json(400, {"error": f'body: {{"roles": {{"<url>": one of {list(ROLES)}}}}}'})
                    if rt.on_roles is not None:          # supervised: the supervisor's role map is the source
                        code, doc = (rt.on_roles(roles, want["instance_id"]) if "instance_id" in want
                                     else rt.on_roles(roles))
                        return self._json(code, doc)
                    code, doc = rt.apply_roles(roles)
                    return self._json(code, doc)
                try:
                    if own == "capture":
                        return self._json(200, rt.capture_set(
                            bool(want.get("on")),
                            32 if want.get("k") is None else want["k"],
                            bool(want.get("clear")), bool(want.get("renew")),
                            CAPTURE_LEASE_S if want.get("lease_s") is None else want["lease_s"],
                        ))
                    if own == "window":
                        return self._json(200, rt.window(0.0 if want.get("since") is None else want["since"]))
                    if own == "shadow":
                        code, doc = rt.shadow(
                            want["url_a"], want["url_b"],
                            32 if want.get("k") is None else want["k"],
                            8 if want.get("conc") is None else want["conc"],
                            64 if want.get("max_tokens") is None else want["max_tokens"],
                            300.0 if want.get("max_s") is None else want["max_s"],
                            want.get("early_n"),
                        )
                        return self._json(code, doc)
                except (KeyError, TypeError, ValueError, OverflowError) as e:
                    return self._json(400, {"error": f"bad {own} body: {e}"})
                if rt.on_step is None:
                    return self._json(404, {"error": "no supervisor: this router has no roll step API"})
                code, doc = rt.on_step(own, want)
                return self._json(code, doc)
            # the client allowlist: a relay entry only (the front's own /health, /ready are the router's own above; its
            # /info has no meaning across servers: 404 here); lowercase or other methods never relay
            op_ok = operator_key_ok(self.headers)
            dest = client_route(method, self.path, metrics_ok=op_ok, nonchat=rt.nonchat) \
                if method in ("GET", "POST") else None
            if dest is None or CLIENT_ROUTES.get((method, dest), "relay") != "relay":
                return self._refuse(404 if canon == "/info" or dest is not None else route_refusal(method, self.path, rt.nonchat))
            if rt.client_api_key and not (op_ok and dest == "/metrics") and not _client_key_ok(self.headers, rt.client_api_key):
                return self._fail(401, "missing or wrong API key", "AuthenticationError",
                                  [("WWW-Authenticate", "Bearer")])
            self.dest = dest
            raw = self._body(n) if method == "POST" else None
            if method == "POST" and raw is None:
                return None
            with rt.lock:
                draining = rt.draining
                capture_maybe = rt.capture_on
            if draining:
                return self._fail(503, "router draining", "ServiceUnavailable")
            try:
                body = json.loads(raw) if raw else None
            except ValueError:
                body = None
            self._req_body = body if isinstance(body, dict) else None     # --resume-cut rebuilds the prompt from it
            # P2: a stream is complete only when every choice the REQUEST asked for (n, default 1) ended with a
            # finish_reason (keyed on the request, so a choice without chunks is still accounted for)
            try:
                self.want_n = max(1, int(body.get("n") or 1)) if isinstance(body, dict) else 1
            except (TypeError, ValueError, OverflowError):
                self.want_n = 1
            if capture_maybe and isinstance(body, dict) and ("prompt" in body or "messages" in body):
                with rt.lock:                      # T3-b's capture ring (in memory; never logged)
                    rt.capture_expire()
                    if rt.capture_on and rt.capture is not None:
                        rt.capture.append((self.dest, raw))
            jm = VJOB_ID.fullmatch(self.dest)
            if jm is not None:                     # a video job's poll / clip: ONLY the replica that created it
                return self._job_route(jm.group(1), method, raw)
            pick_body = body if isinstance(body, dict) else None
            fb_reason = needs_stock(self.dest, pick_body) if (rt.stock_reps and method == "POST" and pick_body is not None) else None
            self._pool = ("stock" if fb_reason is not None else "primary") if rt.stock_reps else None
            self._stock_reason = fb_reason
            pool_hdrs = ((("X-Serve-Pool", "stock"), ("X-Serve-Fallback-Reason", fb_reason))
                         if fb_reason is not None else
                         ((("X-Serve-Pool", "primary"),) if rt.stock_reps else ()))

            with rt.lock:
                if rt.max_open > 0 and rt.open >= rt.max_open:
                    rt.rejected_429 += 1
                    over_cap = True
                    cap_max_open = rt.max_open
                else:
                    rt.open += 1
                    over_cap = False
                    cap_max_open = 0
            if over_cap:
                return self._fail(429, f"router at capacity ({cap_max_open} open requests)", "RateLimitError",
                                  extra=pool_hdrs)

            def pick_one(exclude=()):
                if fb_reason is not None:
                    return rt.pick_stock(pick_body, exclude=exclude)
                if "pick_with_owner" in rt.__dict__ or type(rt).pick_with_owner is not Router.pick_with_owner:
                    rr, kk, ow = rt.pick_with_owner(pick_body, exclude=exclude)
                    return rr, kk, ow, 0
                return rt.pick_with_work(pick_body, exclude=exclude)

            self._pick_one = pick_one
            r, keys, got, role, pd_kv, pd_consumed = None, [], None, "", False, False
            self._pf_work = 0
            try:
                r, keys, owner, pf_work = pick_one()
                if r is None and pf_work == -1:
                    with rt.lock:
                        rt.rejected_429 += 1
                        if fb_reason is None:
                            rt.rejected_429_per_replica += 1
                        cap_per_rep = rt.max_open_per_replica
                    return self._fail(429, f"all ready servers at capacity ({cap_per_rep} open/server)",
                                      "RateLimitError", extra=pool_hdrs)
                self._pf_work = pf_work if pf_work > 0 else 0
                t_wait = time.time()
                if r is None:
                    if fb_reason is None:
                        with rt.lock:
                            rt.pending += 1
                    try:
                        while r is None:
                            with rt.lock:
                                wait_ready_s, draining = rt.wait_ready_s, rt.draining
                            if time.time() - t_wait >= wait_ready_s or draining:
                                break
                            if client_hung_up(self.connection):          # nobody is waiting any more: drop it
                                with rt.lock:
                                    rt.client_gone += 1
                                self.close_connection = True
                                return None
                            time.sleep(0.25)  # e.g. one server restarting, the other just started draining: wait for one
                            r, keys, owner, pf_work = pick_one()
                            if r is None and pf_work == -1:
                                with rt.lock:
                                    rt.rejected_429 += 1
                                    if fb_reason is None:
                                        rt.rejected_429_per_replica += 1
                                    cap_per_rep = rt.max_open_per_replica
                                return self._fail(429,
                                                  f"all ready servers at capacity ({cap_per_rep} open/server)",
                                                  "RateLimitError", extra=pool_hdrs)
                            self._pf_work = pf_work if pf_work > 0 else 0
                    finally:
                        if fb_reason is None:
                            with rt.lock:
                                rt.pending -= 1
                if r is None:
                    if fb_reason is not None:
                        with rt.lock:
                            rt.stock_unavailable += 1
                        return self._fail(503, f"no stock server is ready ({fb_reason})", "ServiceUnavailable",
                                          extra=pool_hdrs)
                    return self._fail(503, "no server is ready", "ServiceUnavailable", extra=pool_hdrs)
                pd_eligible = (fb_reason is None and self.dest not in rt.nonchat and isinstance(body, dict)
                               and ("prompt" in body or "messages" in body) and "kv_transfer_params" not in body)
                orig_raw, pd_raw, pd_done = raw, raw, False
                with rt.lock:
                    role = r.role
                if role == "decode" and pd_eligible:
                    pd_raw, pd_done = self._prefill_first(body, orig_raw), True
                    pd_kv = pd_raw is not orig_raw
                send_raw = pd_raw if role == "decode" else orig_raw
                got = self._relay(r, method, send_raw, owner=owner)
                if got.startswith("overloaded"):
                    with rt.lock:
                        rt.rejected_429 += 1
                    return self._fail(429, "router overloaded", "RateLimitError", extra=pool_hdrs)
                if got.startswith("refused"):
                    rt.down(r, got)
                    if self._pf_work > 0:
                        rt.prefill_done(r, self._pf_work)
                        self._pf_work = 0
                    rt.done(r)
                    r2, keys, owner, pf_work = pick_one(exclude=(r,))
                    if r2 is None:
                        r = None
                        if pf_work == -1:
                            with rt.lock:
                                rt.rejected_429 += 1
                                if fb_reason is None:
                                    rt.rejected_429_per_replica += 1
                                cap_per_rep = rt.max_open_per_replica
                            return self._fail(429,
                                              f"all ready servers at capacity ({cap_per_rep} open/server)",
                                              "RateLimitError", extra=pool_hdrs)
                        if fb_reason is not None:
                            with rt.lock:
                                rt.stock_unavailable += 1
                            return self._fail(503, f"no stock server is ready ({fb_reason})", "ServiceUnavailable",
                                              extra=pool_hdrs)
                        return self._fail(503, "no server is ready", "ServiceUnavailable", extra=pool_hdrs)
                    self._pf_work = pf_work if pf_work > 0 else 0
                    r = r2
                    with rt.lock:
                        role = r.role
                    if role == "decode" and pd_eligible and not pd_done:
                        pd_raw, pd_done = self._prefill_first(body, orig_raw), True
                        pd_kv = pd_raw is not orig_raw
                    send_raw = pd_raw if role == "decode" else orig_raw
                    got = self._relay(r, method, send_raw, owner=owner)
                    if got.startswith("overloaded"):
                        with rt.lock:
                            rt.rejected_429 += 1
                        return self._fail(429, "router overloaded", "RateLimitError", extra=pool_hdrs)
                    if got.startswith("refused"):
                        rt.down(r, got)
                        if fb_reason is not None:
                            with rt.lock:
                                rt.stock_unavailable += 1
                            return self._fail(502, f"no stock server accepted the request ({fb_reason})", "BadGateway",
                                              extra=pool_hdrs)
                        return self._fail(502, "no server accepted the request", "BadGateway", extra=pool_hdrs)
                if pd_kv and role == "decode":
                    pd_consumed = True
            finally:
                if r is not None:
                    if self._pf_work > 0:
                        rt.prefill_done(r, self._pf_work)
                        self._pf_work = 0
                    attempted = got is not None and not str(got).startswith(("refused", "overloaded"))
                    if attempted:
                        with rt.lock:
                            pol, min_match = rt.policy, rt.min_match
                        if pol in ("least-homes", "least-homes-work") and min_match > 0 and len(keys) >= min_match:
                            rt.touch_home(r, keys[min_match - 1])
                    rt.done(r)
                    if attempted:   # T3-b: this replica's outcome
                        rt.outcome(r, getattr(self, "ttft_ms", None),
                                   got == "relayed" and getattr(self, "up_status", 0) == 200)
                with rt.lock:
                    if pd_kv and not pd_consumed:
                        rt.pd["prefill_unconsumed"] += 1
                    rt.open -= 1

        def _prefill_first(self, body, raw):
            """P/D: the prompt's KV from a prefill replica (its path is this request's client route, self.dest), then the
            decode leg carries it. A prefill replica that refuses (connect error or 503) is marked down and retried once
            on another ready prefill replica before falling back to local prefill on the decoder; a post-connect read
            error falls back locally without marking a busy prefill replica down."""
            r, pf_keys, _, pf_work = rt.pick_with_work(body, role="prefill")
            if r is None:
                with rt.lock:
                    rt.pd["prefill_local"] += 1
                return raw
            payload = None
            exclude = ()
            kv = None
            for attempt in range(2):
                refused = None
                connected = False

                def _on_connect(_conn):
                    nonlocal connected
                    connected = True

                try:
                    if payload is None:
                        payload = prefill_body(body)
                    conn, resp = open_url(r.url + self.dest, "POST", payload,
                                          {"Content-Type": "application/json", "X-Request-Id": str(uuid.uuid4())},
                                          connect_s=rt.connect_timeout, read_s=600.0, on_connect=_on_connect)
                    try:
                        data, status = resp.read(), resp.status
                    finally:
                        conn.close()
                    if status == 503:
                        refused = "refused prefill leg: 503 (draining or not ready)"
                    elif status == 200:
                        kv = json.loads(data).get("kv_transfer_params")
                except (OSError, http.client.HTTPException) as exc:
                    # Local router FD exhaustion (EMFILE/ENFILE) is not the prefill replica's fault: fall back to local
                    # prefill without marking it down (same rule as the /ready poll).
                    if not connected and getattr(exc, "errno", None) not in (errno.EMFILE, errno.ENFILE):
                        refused = "refused prefill leg: connect error"
                except (ValueError, AttributeError):
                    kv = None
                finally:
                    if pf_work > 0:
                        rt.prefill_done(r, pf_work)
                        pf_work = 0
                    with rt.lock:
                        pf_pol, pf_min_match = rt.policy, rt.min_match
                    if refused is None and pf_pol in ("least-homes", "least-homes-work") and pf_min_match > 0 and len(pf_keys) >= pf_min_match:
                        rt.touch_home(r, pf_keys[pf_min_match - 1])
                    rt.done(r)
                if refused is not None:
                    rt.down(r, refused)
                    if attempt == 0:
                        exclude = exclude + (r,)
                        r, pf_keys, _, pf_work = rt.pick_with_work(body, exclude=exclude, role="prefill")
                        if r is not None:
                            continue
                break
            kv = kv if isinstance(kv, dict) and kv else None
            with rt.lock:
                rt.pd["prefill_legs" if kv else "prefill_errors"] += 1
            return json.dumps({**body, "kv_transfer_params": kv}).encode() if kv else raw

        def _relay(self, r, method, raw, owner=None):
            self.t_relay, self.ttft_ms, self.up_status = time.time(), None, 0
            skip_hdrs = {"host", "content-length", "authorization"} if rt.client_api_key else {"host", "content-length"}
            hdrs = {k: v for k, v in self.headers.items() if k.lower() not in skip_hdrs}
            if rt.client_api_key and rt.key:
                hdrs["Authorization"] = f"Bearer {rt.key}"
            # disconnect propagation: while the engine queues / prefills / streams, a client that hangs
            # up must abort the engine request. A watcher closes the UPSTREAM socket on the client's EOF; the engine
            # sees the disconnect and aborts. A request whose client is gone is never retried elsewhere.
            gone, stop = threading.Event(), threading.Event()

            def watch(conn):
                def run():
                    while not stop.wait(0.1):
                        if client_hung_up(self.connection):
                            gone.set()
                            sock = conn.sock        # None once the relay has closed the engine connection
                            if sock is not None:
                                try:
                                    sock.shutdown(socket.SHUT_RDWR)
                                except OSError:
                                    pass
                            return
                threading.Thread(target=run, daemon=True).start()
            try:
                try:
                    conn, up = open_url(r.url + self.dest, method, raw, hdrs, connect_s=rt.connect_timeout, on_connect=watch)
                except OSError as exc:
                    if gone.is_set():
                        return self._client_gone()
                    if getattr(exc, "errno", None) in (errno.EMFILE, errno.ENFILE):
                        return "overloaded: router fd limit (EMFILE)"
                    return "refused the request: connect error"   # nothing sent to the client yet: the caller retries elsewhere
                except http.client.HTTPException:
                    if gone.is_set():
                        return self._client_gone()
                    return "refused the request: connect error"   # nothing sent to the client yet: the caller retries elsewhere
                if gone.is_set():
                    conn.close()
                    return self._client_gone()
                with rt.lock:
                    if not r.streams:
                        r.progress_t = time.time()
                    r.streams.add(conn)
                try:
                    return self._relay_up(r, conn, up, gone, owner=owner)
                finally:
                    with rt.lock:
                        r.streams.discard(conn)
            finally:
                stop.set()

        def _job_route(self, jid, method, raw):
            r, code, err_type, why = rt.vjob_acquire(jid)
            if r is None:
                return self._fail(code, why, err_type)
            try:
                got = self._relay(r, method, raw)
                if got.startswith("overloaded"):
                    with rt.lock:
                        rt.rejected_429 += 1
                    return self._fail(429, "router overloaded", "RateLimitError")
                if got.startswith("refused"):      # never another replica: the job is not there
                    return self._fail(503, "the video job's server is not accepting requests (draining or restarting); "
                                           "retry, or create the job again", "ServiceUnavailable")
            finally:
                rt.done(r)
                with rt.lock:
                    rt.open -= 1
            return None

        def _client_gone(self):
            with rt.lock:
                rt.client_gone += 1
            self.close_connection = True
            return "client gone"

        def _relay_up(self, r, conn, up, gone, owner=None):
            if up.status == 503:                   # draining or not ready: nothing sent yet, so send it to another server
                up.read()
                conn.close()
                return "refused the request: 503 (draining or not ready)"
            self._gone = gone
            try:
                return self._stream(r, up, owner=owner)
            except (BrokenPipeError, ConnectionResetError):
                return self._client_gone()           # a write to the client failed: it hung up; the upstream closes below
            finally:
                conn.close()

        def _stream(self, r, up, owner=None):
            self.up_status = up.status
            self.send_response(up.status)
            for k, v in up.headers.items():
                if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                    self.send_header(k, v)
            self.send_header("X-Recipe-Server", r.url)
            pool = getattr(self, "_pool", None)
            if pool:
                self.send_header("X-Serve-Pool", pool)
            fb_reason = getattr(self, "_stock_reason", None)
            if fb_reason:
                self.send_header("X-Serve-Fallback-Reason", fb_reason)
                with rt.lock:
                    rt.stock_routed += 1
                    rt.stock_reasons[fb_reason] = rt.stock_reasons.get(fb_reason, 0) + 1
            with rt.lock:
                mode = r.mode
            if mode and not up.headers.get("X-Serve-Mode"):   # the serving replica's mode (its own label wins)
                self.send_header("X-Serve-Mode", mode)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            sse = up.status == 200 and (up.headers.get("Content-Type") or "").startswith("text/event-stream")
            # P2 (an engine can end a stream without a finish_reason): an SSE stream is a completion only if each choice index 0..n-1 of the request ended
            # with a non-null finish_reason. The engine's [DONE] is held back until the stream ends: otherwise the
            # client gets an error event instead (never [DONE] after a truncated answer), and the stream is counted.
            want = range(getattr(self, "want_n", 1))
            tail, done, finished = b"", False, set()
            rs = (ResumeState() if (sse and getattr(rt, "resume_cut", False) and self.command == "POST"
                                    and self.dest == "/v1/chat/completions" and len(want) == 1
                                    and resumable(getattr(self, "_req_body", None))) else None)

            def scan(b: bytes) -> None:          # whole lines only; JSON only for a line naming a finish_reason
                for line in b.split(b"\n"):
                    if line.startswith(b"data:") and FINISH.search(line):
                        try:
                            for ch in json.loads(line[5:]).get("choices") or []:
                                if ch.get("finish_reason"):
                                    finished.add(int(ch.get("index") or 0))
                        except (ValueError, TypeError, AttributeError):
                            pass

            vans = bytearray() if (self.command == "POST" and self.dest == "/v1/videos"
                                   and 200 <= up.status < 300) else None    # a video create: its answer names the job

            def send(b: bytes) -> None:
                if b:
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(b), b))
                    self.wfile.flush()
            try:
                while True:
                    try:
                        chunk = up.read1(65536) if hasattr(up, "read1") else up.read(65536)
                    except (OSError, http.client.HTTPException):
                        if getattr(self, "_gone", None) is not None and self._gone.is_set():
                            return self._client_gone()      # WE closed it: the client hung up mid-stream
                        # the ENGINE side failed (RemoteDisconnected included), not the client: count it, tell an SSE
                        # client, and END the connection either way (a request with no complete answer
                        # ends its connection)
                        self.close_connection = True
                        with rt.lock:
                            rt.cut_streams += 1
                        if rs is not None and not finished and not rs.tool and not done:
                            # --resume-cut: the answer so far is the client's; another server continues it from the
                            # same tokens (raw completion on the chat prompt + the streamed text), spliced into this stream
                            res = self._resume(r, rs, send)
                            if res == "gone":                  # the client hung up while we resumed: not a failure
                                return self._client_gone()
                            if res:
                                with rt.lock:
                                    rt.resumed_streams += 1
                                self.wfile.write(b"0\r\n\r\n")
                                return "relayed"
                            with rt.lock:
                                rt.resume_failed += 1
                        if sse:
                            send(sse_error("the server's stream broke before the answer finished", "StreamCut"))
                            self.wfile.write(b"0\r\n\r\n")
                        return "cut"
                    if not chunk:
                        break
                    now_t = time.time()
                    with rt.lock:
                        r.progress_t = now_t
                    if self.ttft_ms is None:           # T3-b: time to the engine's first byte, per replica
                        self.ttft_ms = round((time.time() - self.t_relay) * 1e3, 1)
                        pf_work = getattr(self, "_pf_work", 0)
                        if pf_work:
                            rt.prefill_done(r, pf_work)
                            self._pf_work = 0
                    if not sse:
                        if vans is not None:
                            vans = vans + chunk if len(vans) + len(chunk) <= 1 << 20 else None
                        send(chunk)
                        continue
                    if done:                           # hold [DONE] (and anything after it) until the end
                        continue
                    buf = tail + chunk
                    marker = DONE_LINE.search(buf) if b"[DONE]" in buf else None
                    if marker:
                        i = marker.start()
                        scan(buf[:i])
                        if rs is not None:
                            rs.feed(buf[:i])
                        send(buf[:i])
                        tail, done = b"", True
                        continue
                    keep = buf.rfind(b"\n") + 1       # forward whole lines; a partial line waits for the next read
                    scan(buf[:keep])
                    if rs is not None:
                        rs.feed(buf[:keep])
                    send(buf[:keep])
                    tail = buf[keep:]
                if sse and DONE_LINE.match(tail + b"\n"):
                    tail, done = b"", True
                if sse:
                    scan(tail)
                send(tail)
                if vans is not None or (self.command == "POST" and self.dest == "/v1/videos" and 200 <= up.status < 300):
                    jid = None
                    try:
                        d = json.loads(bytes(vans)) if vans is not None else None
                        jid = d.get("id") if isinstance(d, dict) else None
                    except (ValueError, UnicodeDecodeError):
                        jid = None
                    if owner is not None and isinstance(jid, str) and VJOB_ID.fullmatch("/v1/videos/" + jid):
                        rt.vjob_put(jid, owner)
                    else:                          # no readable id or missing captured owner: fail closed, counted
                        with rt.lock:
                            rt.vjob_unrecorded += 1
                fin = all(i in finished for i in want)
                if sse and not fin:
                    with rt.lock:
                        rt.truncated_streams += 1
                    send(sse_error("the server's stream ended without a finish_reason: the answer is truncated",
                                   "TruncatedStream"))
                elif sse and done:
                    send(DONE + b"\n\n")
            except OSError:                            # the client went away BEFORE its answer ended: a real hang-up
                return self._client_gone()
            try:
                self.wfile.write(b"0\r\n\r\n")
            except OSError:                            # it left after reading the whole answer ([DONE] included):
                self.close_connection = True           # not a hang-up; only this connection ends
            return "relayed" if not sse or all(i in finished for i in want) else "truncated"

        def _resume(self, dead, rs, send):
            """Continue a cut chat stream on another ready server. True: the answer ended. "gone": the client hung up
            (the resumed engine request is closed). False (caller: StreamCut) when no server takes it, the prompt cannot
            be rebuilt, or the resumed stream breaks (also after its first byte)."""
            pick = getattr(self, "_pick_one", None)
            body = getattr(self, "_req_body", None)
            gone = getattr(self, "_gone", None)
            if gone is not None and gone.is_set():
                return "gone"
            if pick is None or body is None:
                return False
            r2, _keys, _owner, pf_work = pick(exclude=(dead,))
            if r2 is None:
                return False
            try:
                return self._resume_on(r2, body, rs, send)
            finally:
                if pf_work and pf_work > 0:
                    rt.prefill_done(r2, pf_work)
                rt.done(r2)

        def _post_json(self, r, path, doc):
            conn, up = open_url(r.url + path, "POST", json.dumps(doc).encode(), {"Content-Type": "application/json"},
                                connect_s=rt.connect_timeout, read_s=60.0)
            try:
                data = up.read()
            finally:
                conn.close()
            if up.status != 200:
                raise ValueError(f"{path}: HTTP {up.status}")
            return json.loads(data)

        def _resume_on(self, r2, body, rs, send) -> bool:
            plan = resume_plan(body, rs)
            try:
                tok = self._post_json(r2, "/tokenize", plan["tok_chat"])
                ids = tok["tokens"]
                if not isinstance(ids, list):
                    return False
                gids = self._post_json(r2, "/tokenize", plan["tok_gen"])["tokens"] if plan["tok_gen"] else []
            except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
                return False
            if not isinstance(gids, list):
                return False
            # the completion budget: what the client asked minus what it got, and never past the context. A raw
            # /v1/completions without max_tokens gets the ENGINE default (16 on vLLM / sglang), so it is always set.
            mml = tok.get("max_model_len") if isinstance(tok, dict) else None
            room = mml - len(ids) - len(gids) if isinstance(mml, int) and not isinstance(mml, bool) else None
            left = [x for x in (None if plan["max_tokens"] is None else plan["max_tokens"] - len(gids), room)
                    if x is not None]
            if not left:
                return False                        # no client budget and no context size: StreamCut, never truncate
            out = ResumeOut(rs, plan["mode"], body.get("tools"), send, plan["include_usage"], body.get("model"))
            if min(left) <= 0:
                try:
                    out.finish("length", None, len(ids), len(gids))
                except (OSError, BrokenPipeError):
                    return "gone"
                return True
            comp = dict(plan["comp"], prompt=list(ids) + list(gids), max_tokens=min(left))
            hung, stop, gone = threading.Event(), threading.Event(), getattr(self, "_gone", None)

            def watch(conn):                        # like _relay's watcher: a client hang-up closes the resumed request
                def run():
                    while not stop.wait(0.1):
                        if (gone is not None and gone.is_set()) or client_hung_up(self.connection):
                            hung.set()
                            sock = conn.sock
                            if sock is not None:
                                try:
                                    sock.shutdown(socket.SHUT_RDWR)
                                except OSError:
                                    pass
                            return
                threading.Thread(target=run, daemon=True).start()
            try:
                return self._resume_stream(r2, comp, out, ids, gids, watch, hung)
            finally:
                stop.set()

        def _resume_stream(self, r2, comp, out, ids, gids, watch, hung):
            try:
                conn, up = open_url(r2.url + "/v1/completions", "POST", json.dumps(comp).encode(),
                                    {"Content-Type": "application/json"}, connect_s=rt.connect_timeout,
                                    on_connect=watch)
            except (OSError, http.client.HTTPException):
                return "gone" if hung.is_set() else False
            with rt.lock:
                if not r2.streams:
                    r2.progress_t = time.time()
                r2.streams.add(conn)
            try:
                if up.status != 200:
                    return False
                tail, fin, usage = b"", None, None
                while True:
                    try:
                        chunk = up.read1(65536) if hasattr(up, "read1") else up.read(65536)
                    except (OSError, http.client.HTTPException):
                        return "gone" if hung.is_set() else False
                    if not chunk:
                        break
                    r2.progress_t = time.time()
                    buf = tail + chunk
                    keep = buf.rfind(b"\n") + 1
                    tail = buf[keep:]
                    for line in buf[:keep].split(b"\n"):
                        if not line.startswith(b"data:") or DONE_LINE.match(line):
                            continue
                        try:
                            d = json.loads(line[5:])
                        except ValueError:
                            continue
                        if not isinstance(d, dict):
                            continue
                        if isinstance(d.get("usage"), dict):
                            usage = d["usage"]
                        choices = d.get("choices")
                        if not isinstance(choices, list):
                            continue
                        for ch in choices:
                            if not isinstance(ch, dict):
                                continue
                            t = ch.get("text")
                            if isinstance(t, str) and t:
                                try:
                                    out.text(t)
                                except (OSError, BrokenPipeError):
                                    return "gone"
                            fr = ch.get("finish_reason")
                            if isinstance(fr, str) and fr:
                                fin = fr
                if hung.is_set():
                    return "gone"
                if fin is None:                     # a clean EOF without finish_reason: StreamCut, not resumed again
                    return False
                try:
                    out.finish(fin, usage, len(ids), len(gids))
                except (OSError, BrokenPipeError):
                    return "gone"
                return True
            finally:
                with rt.lock:
                    r2.streams.discard(conn)
                conn.close()

        def __getattr__(self, name):
            # EVERY method (DELETE, PUT, PATCH, OPTIONS, HEAD, TRACE, CONNECT, lowercase, unknown) takes the same
            # _route on the request line's own method: route_refusal's 405 / 404, never the stdlib's 501;
            # an aliased handler can never relay, since routing keys on self.command
            if name.startswith("do_"):
                return self._route
            raise AttributeError(name)
    return H


def body_length(values: list) -> int:
    """The request body's length from its Content-Length header(s): ONE ASCII-digits value (re.fullmatch [0-9]+ on
    the stripped value: int() alone takes '+12', ' 12', '1_2' and str.isdigit() takes non-ASCII digits like 0xB2,
    the same rule as the front); none = 0; several, or anything else = -1 (refused: 400 + close)."""
    if not values:
        return 0
    if len(values) > 1:
        return -1
    v = str(values[0]).strip()
    return int(v) if re.fullmatch(r"[0-9]+", v) else -1


ROUTER_OWN = {("GET", "/health"): "health", ("GET", "/ready"): "ready", ("GET", "/router/stats"): "stats",
              ("POST", "/router/mode"): "mode",
              # T3-b's step API (ROLL-STEP-API C), loopback client
              ("POST", "/router/roll"): "roll", ("POST", "/router/promote"): "promote", ("POST", "/router/drain"): "drain",
              ("POST", "/router/rollback"): "rollback", ("POST", "/router/capture"): "capture",
              ("POST", "/router/reshape"): "reshape",
              ("POST", "/router/shadow"): "shadow", ("POST", "/router/window"): "window",
              ("POST", "/router/roles"): "roles"}
ROUTER_OWN_PATHS = {p for _, p in ROUTER_OWN}


FINISH = re.compile(rb'"finish_reason"\s*:\s*"')       # a non-null finish_reason in an SSE data event
DONE = b"data: [DONE]"
# A read boundary is not a line ending. Match only complete SSE data lines with horizontal ASCII spacing.
DONE_LINE = re.compile(rb"^data:[ \t]*\[DONE\][ \t]*\r?(?=\n)", re.MULTILINE)


RESUME_SAMPLING = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
                   "repetition_penalty", "stop", "stop_token_ids", "seed", "ignore_eos", "min_tokens", "logit_bias")
RESUME_TOKENIZE = ("tools", "chat_template_kwargs", "chat_template", "documents", "mm_processor_kwargs")
THINK_END, TOOL_START = "</think>", "<tool_call>"


def resumable(body) -> bool:
    """A chat request --resume-cut can continue: text messages, one choice, no logprobs / structured output / echo."""
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        return False
    n = body.get("n")
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n != 1):
        return False
    if body.get("logprobs") or body.get("top_logprobs") or body.get("echo"):
        return False
    if any(body.get(k) for k in ("response_format", "guided_json", "guided_regex", "guided_choice",
                                 "guided_grammar", "structured_outputs")):
        return False
    tc = body.get("tool_choice")
    return tc in (None, "auto", "none")


class ResumeState:
    """What the client has been sent on a chat SSE stream: reasoning / content text, ids, and whether a tool call began."""
    def __init__(self):
        self.reasoning, self.content, self.tool = [], [], False
        self.rkey, self.id, self.model, self.created = "reasoning", None, None, None

    def feed(self, b: bytes) -> None:
        for line in b.split(b"\n"):
            if not line.startswith(b"data:") or b"[DONE]" in line[:16]:
                continue
            try:
                d = json.loads(line[5:])
            except ValueError:
                continue
            if not isinstance(d, dict):
                continue
            if self.id is None and d.get("id"):
                self.id, self.model, self.created = d.get("id"), d.get("model"), d.get("created")
            choices = d.get("choices")
            if not isinstance(choices, list):
                continue
            for ch in choices:
                if not isinstance(ch, dict):
                    continue
                dl = ch.get("delta")
                if not isinstance(dl, dict):
                    continue
                for k in ("reasoning_content", "reasoning"):
                    v = dl.get(k)
                    if isinstance(v, str) and v:
                        self.rkey = k
                        self.reasoning.append(v)
                c = dl.get("content")
                if isinstance(c, str) and c:
                    self.content.append(c)
                if dl.get("tool_calls"):
                    self.tool = True


def resume_plan(body: dict, rs: ResumeState) -> dict:
    """The two /tokenize requests and the /v1/completions body that continue rs on another server."""
    base = {"model": body["model"]} if "model" in body else {}
    tok_chat = dict(base, messages=body["messages"], add_generation_prompt=True,
                    **{k: body[k] for k in RESUME_TOKENIZE if k in body})
    reasoning, content = "".join(rs.reasoning), "".join(rs.content)
    kw = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
    thinking = kw.get("enable_thinking", True) is not False
    if content or not thinking:
        mode = "content"
        gen = ((reasoning + ("" if reasoning.endswith("\n") else "\n") + THINK_END
                + ("" if content.startswith("\n") else "\n\n")) if thinking else "") + content
    else:
        mode, gen = "reasoning", reasoning
    tok_gen = dict(base, prompt=gen, add_special_tokens=False) if gen else None
    comp = dict(base, stream=True, **{k: body[k] for k in RESUME_SAMPLING if k in body})
    so = body.get("stream_options")
    if isinstance(so, dict) and so.get("include_usage"):
        comp["stream_options"] = {"include_usage": True}
    mx = body.get("max_completion_tokens")
    if mx is None:
        mx = body.get("max_tokens")
    return {"tok_chat": tok_chat, "tok_gen": tok_gen, "comp": comp, "mode": mode, "content_sent": bool(content),
            "max_tokens": int(mx) if isinstance(mx, int) and not isinstance(mx, bool) else None,
            "include_usage": "stream_options" in comp}


def _hold(text: str, mark: str) -> int:
    """Length of the longest suffix of text that is a proper prefix of mark (held back: the mark may straddle reads)."""
    for n in range(min(len(mark) - 1, len(text)), 0, -1):
        if mark.startswith(text[-n:]):
            return n
    return 0


def parse_tool_calls(text: str, tools) -> list | None:
    """qwen3_coder tool calls (<tool_call><function=NAME><parameter=K>\nV\n</parameter></function></tool_call>) as
    OpenAI tool_calls; argument values typed by the tool's JSON schema (string stays text, else JSON when it parses).
    None when the text holds no complete call."""
    props = {}
    if isinstance(tools, list):
        for t in tools:
            f = t.get("function") if isinstance(t, dict) else None
            if isinstance(f, dict) and isinstance(f.get("name"), str):
                params = f.get("parameters")
                pdict = params.get("properties") if isinstance(params, dict) else None
                props[f["name"]] = pdict if isinstance(pdict, dict) else {}
    calls = []
    for m in re.finditer(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", text, re.S):
        name, inner = m.group(1).strip(), m.group(2)
        args = {}
        for pm in re.finditer(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", inner, re.S):
            k, v = pm.group(1).strip(), pm.group(2)
            pentry = props.get(name, {}).get(k)
            typ = pentry.get("type") if isinstance(pentry, dict) else None
            if typ != "string":
                try:
                    v = json.loads(v)
                except ValueError:
                    pass
            args[k] = v
        calls.append({"index": len(calls), "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    return calls or None


class ResumeOut:
    """Raw completion text -> chat.completion.chunk events on the client's stream (same id / model / created; no role
    chunk): reasoning until </think>, then content; a <tool_call> block is held to the end and sent as tool_calls."""
    def __init__(self, rs: ResumeState, mode: str, tools, send, include_usage: bool = False, model=None):
        self.rs, self.mode, self.tools, self.send, self.include_usage = rs, mode, tools, send, include_usage
        if rs.id is None:
            rs.id, rs.created = "chatcmpl-" + uuid.uuid4().hex, int(time.time())
        if rs.model is None:
            rs.model = model
        self.pend, self.toolbuf, self.content_sent = "", None, bool(rs.content)

    def _chunk(self, delta: dict, finish=None, usage=None) -> None:
        d = {"id": self.rs.id, "object": "chat.completion.chunk", "created": self.rs.created, "model": self.rs.model,
             "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}]}
        if usage is not None:
            d = dict(d, choices=[], usage=usage)
        self.send(b"data: " + json.dumps(d, ensure_ascii=False).encode() + b"\n\n")

    def _content(self, t: str) -> None:
        if not self.content_sent:
            t = t.lstrip("\n")
        if t:
            self.content_sent = True
            self._chunk({"content": t})

    def text(self, t: str, final: bool = False) -> None:
        if self.toolbuf is not None:
            self.toolbuf += t
            return
        s = self.pend + t
        self.pend = ""
        if self.mode == "reasoning":
            i = s.find(THINK_END)
            if i < 0:
                h = 0 if final else _hold(s, THINK_END)
                if s[:len(s) - h]:
                    self._chunk({self.rs.rkey: s[:len(s) - h]})
                self.pend = s[len(s) - h:]
                return
            if s[:i]:
                self._chunk({self.rs.rkey: s[:i]})
            self.mode, s = "content", s[i + len(THINK_END):]
        i = s.find(TOOL_START) if self.tools else -1
        if i >= 0:
            self._content(s[:i])
            self.toolbuf = s[i:]
            return
        h = 0 if (final or not self.tools) else _hold(s, TOOL_START)
        self._content(s[:len(s) - h])
        self.pend = s[len(s) - h:]

    def finish(self, reason: str, usage, n_prompt: int, n_gen: int) -> None:
        self.text("", final=True)
        if self.toolbuf is not None:
            calls = parse_tool_calls(self.toolbuf, self.tools)
            if calls:
                self._chunk({"tool_calls": calls})
                reason = "tool_calls" if reason == "stop" else reason
            else:
                self._content(self.toolbuf)
        self._chunk({}, finish=reason)
        if usage is None and self.include_usage:       # the client asked for usage: send it even if the engine did not
            usage = {}
        if usage is not None:
            ct = usage.get("completion_tokens")
            done = ct if isinstance(ct, int) and not isinstance(ct, bool) and ct >= 0 else 0
            cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                      if isinstance(usage.get("prompt_tokens_details"), dict) else None)
            u = {"prompt_tokens": n_prompt, "completion_tokens": n_gen + done, "total_tokens": n_prompt + n_gen + done,
                 "router_resumed": True}
            if isinstance(cached, int) and not isinstance(cached, bool) and cached >= 0:
                u["prompt_tokens_details"] = {"cached_tokens": min(cached, n_prompt)}
            self._chunk({}, usage=u)
        self.send(DONE + b"\n\n")


def sse_error(message: str, kind: str) -> bytes:
    return b"data: " + json.dumps({"error": {"message": message, "type": kind, "code": 502}}).encode() + b"\n\n"


def main(argv: list[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="router", description=__doc__.split("\n\n")[0])
    ap.add_argument("--replicas", default="", help="comma-separated server URLs")
    ap.add_argument("--stock-replicas", default="",
                    help="comma-separated stock server URLs for requests the primary pool cannot serve "
                         "(logprobs, grammar/structured output, strict/forced tools, penalties, min_p, min_tokens, "
                         "logit_bias, custom logit processors, multimodal)")
    ap.add_argument("--stock-ready-path", default="",
                    help="health/readiness path for --stock-replicas (default: same as --ready-path)")
    ap.add_argument("--replicas-dns", default="", help="HOST:PORT re-resolved every poll (k8s headless Service)")
    ap.add_argument("--replicas-scheme", default="http", choices=("http", "https"),
                    help="--replicas-dns URLs: https for replicas on other hosts (http only reaches loopback replicas); "
                         "with https each resolved address is verified against the DNS NAME (a certificate for the "
                         "service name works; no IP SANs needed). With --replicas-dns set, a static https replica "
                         "given by IP is checked against that name too")
    ap.add_argument("--replicas-ca", default=None, help="CA file the https replicas' certificates chain to")
    ap.add_argument("--per-server-users", type=int, default=0, help="the cell's users: /router/stats load.desired")
    ap.add_argument("--ready-min", default="1", help="servers ready before the router's /ready is 200: N or 'all' "
                    "(default 1: a degraded set keeps serving; benchmarks and full-capacity starts pass all)")
    ap.add_argument("--ready-timeout", type=float, default=10.0, help="seconds per /ready poll")
    ap.add_argument("--connect-timeout", type=float, default=5.0,
                    help="seconds to connect to a server (a gone server fails this fast; the request goes elsewhere)")
    ap.add_argument("--debug-picks", action="store_true", help="log every pick (time, server, round-robin index)")
    ap.add_argument("--resume-cut", action=argparse.BooleanOptionalAction,
                    default=resume_cut_from_env(),
                    help="a chat stream its server cuts mid-answer continues on another server (/tokenize + "
                         "/v1/completions from the streamed text); the client sees one answer, no StreamCut. "
                         "On by default; --no-resume-cut or env ROUTER_RESUME_CUT=0/false/no/off turns it off")
    ap.add_argument("--min", type=int, default=1)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1; pass 0.0.0.0 to expose on all interfaces)")
    ap.add_argument("--policy", choices=("prefix", "prefix-work", "least-homes", "least-homes-work", "round-robin", "mode-affinity"), default="round-robin",
                    help="round-robin (default). prefix only for a recipe whose measured LB row backs it: on unique "
                         "prompts its balance rule cost 16%% (UNVERIFIED: an internal measurement, no fair row). "
                         "prefix-work: minimize queued plus uncached prefill chars per replica, releasing prefill work "
                         "at first byte (TTFT). least-homes: sticky home per conversation with skew guards (prefix hits "
                         "stay on home while open <= min(open) + --balance, or unbounded when --balance 0; new "
                         "conversations pick from replicas within open <= min(open) + 1 with the fewest assigned homes). "
                         "least-homes-work: least-homes sticky hits and stale-home spill guard with HoL-aware cold "
                         "placement minimizing (open_prefill + --work-open-weight * open, open, homes) and releasing "
                         "open_prefill at first byte (TTFT). "
                         "mode-affinity: a split fleet "
                         "(servers in different modes): a request with a seen prefix to a prefix-caching server, "
                         "else to a default one, overflow across (affinity.py)")
    ap.add_argument("--work-open-weight", type=int, default=500,
                    help="prefix-work/least-homes-work: char-equivalent weight per open request (default 500)")
    ap.add_argument("--modes", default="", help="mode-affinity: the mode of each --replicas URL, in order (servers "
                    "whose /info reports no mode, e.g. a bare engine); e.g. default,prefix-caching")
    ap.add_argument("--overflow", type=int, default=16,
                    help="mode-affinity: open-request gap at which a request crosses to the other mode's servers")
    ap.add_argument("--balance", type=int, default=2)
    ap.add_argument("--min-match-blocks", type=int, default=2,
                    help="prefix: a server wins a request over rotation only if it holds this many of its leading "
                         "blocks (1 let unique prompts that share an opening block pile onto one server)")
    ap.add_argument("--block-chars", type=int, default=DEFAULT_BLOCK_CHARS,
                    help="prefix block size in characters (default 1024, ~250 tokens of English)")
    ap.add_argument("--stall-s", type=float, default=0.0,
                    help="take out a server whose open streams send no byte for this many s and cut them (0 = off)")
    ap.add_argument("--ready-path", default="/ready", help="/health for bare engines without the recipe front")
    ap.add_argument("--wait-ready-s", type=float, default=10.0,
                    help="a request with no ready server waits this long for one (a rolling restart's gap) before 503")
    ap.add_argument("--max-open", type=int, default=0,
                    help="global in-flight request admission cap (0 = unlimited; excess returns HTTP 429 + Retry-After: 1)")
    ap.add_argument("--max-open-per-replica", type=int, default=0,
                    help="per-replica in-flight request cap (0 = unlimited; spills to under-cap replicas, "
                         "returns HTTP 429 + Retry-After: 1 when all ready replicas are at cap)")
    ap.add_argument("--home-ttl-s", type=float, default=DEFAULT_HOME_TTL_S,
                    help="least-homes: expire inactive conversation home keys after this many seconds (0 = off)")
    ap.add_argument("--home-idle-reset-s", type=float, default=DEFAULT_HOME_IDLE_RESET_S,
                    help="least-homes: reset conversation home counts while keeping warm prefix blocks after the "
                         "pool has been completely idle for this many seconds (0 = off)")
    ap.add_argument("--client-api-key-env", default="CLIENT_API_KEY",
                    help="env var holding the expected inbound client Bearer API key (empty/unset disables auth)")
    a = ap.parse_args(argv)
    urls = [u.strip() for u in a.replicas.split(",") if u.strip()]
    stock_urls = [u.strip() for u in a.stock_replicas.split(",") if u.strip()]
    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    if modes and len(modes) != len(urls):
        print(f"router: --modes names {len(modes)} modes for {len(urls)} --replicas", file=sys.stderr)
        return 2
    dns = None
    if a.replicas_dns:
        host, _, port = a.replicas_dns.rpartition(":")
        if not host or not port.isdigit():
            print(f"router: --replicas-dns {a.replicas_dns!r}: want HOST:PORT", file=sys.stderr)
            return 2
        dns = (host, int(port))
    if a.ready_min != "all" and not (a.ready_min.isdigit() and int(a.ready_min) >= 1):
        print(f"router: --ready-min {a.ready_min!r}: want a number >= 1 or 'all'", file=sys.stderr)
        return 2
    if not (0.0 <= a.stall_s < float("inf")):
        print(f"router: --stall-s {a.stall_s!r}: want a finite number >= 0", file=sys.stderr)
        return 2
    if a.work_open_weight < 0:
        print(f"router: --work-open-weight {a.work_open_weight}: want >= 0", file=sys.stderr)
        return 2
    if a.max_open < 0:
        print(f"router: --max-open {a.max_open}: want >= 0", file=sys.stderr)
        return 2
    if a.max_open_per_replica < 0:
        print(f"router: --max-open-per-replica {a.max_open_per_replica}: want >= 0", file=sys.stderr)
        return 2
    if not (0.0 <= a.home_ttl_s < float("inf")):
        print(f"router: --home-ttl-s {a.home_ttl_s!r}: want a finite number >= 0", file=sys.stderr)
        return 2
    if not (0.0 <= a.home_idle_reset_s < float("inf")):
        print(f"router: --home-idle-reset-s {a.home_idle_reset_s!r}: want a finite number >= 0", file=sys.stderr)
        return 2
    if not urls and not dns:
        print("router: --replicas is empty: give one URL per recipe server (e.g. http://recipe0:8000,http://recipe1:8000)",
              file=sys.stderr)
        return 2
    global REPLICA_CA, REPLICA_TLS_NAME
    REPLICA_CA = a.replicas_ca
    REPLICA_TLS_NAME = replica_tls_name(dns, a.replicas_scheme)
    bads = [replica_refusal(u) for u in urls + stock_urls if replica_refusal(u)]
    if dns and a.replicas_scheme == "http" and not _loopback(dns[0]):
        bads.append(f"{replica_refusal(f'http://{dns[0]}:{dns[1]}')} (--replicas-dns: pass --replicas-scheme https)")
    for bad in bads:                               # R5 H3: named before anything starts (refused, or warned: see the policy)
        if refusing():
            print(f"router: refusing {bad}", file=sys.stderr)
            return 2
        print(f"router: WARNING: {bad}", file=sys.stderr)
    raw_env_key = os.environ.get(a.client_api_key_env) if a.client_api_key_env else None
    client_api_key = raw_env_key or ""
    rt = Router(urls, a.policy, a.balance, a.block_chars, ready_path=a.ready_path, wait_ready_s=a.wait_ready_s,
                dns=dns, per_server=a.per_server_users or None, lo=a.min, hi=a.max or None,
                ready_min=a.ready_min, ready_timeout=a.ready_timeout, debug_picks=a.debug_picks,
                connect_timeout=a.connect_timeout, min_match=a.min_match_blocks, overflow=a.overflow,
                modes=modes or None, work_open_weight=a.work_open_weight,
                stock_urls=stock_urls, stock_ready_path=a.stock_ready_path or None,
                max_open=a.max_open, max_open_per_replica=a.max_open_per_replica,
                home_ttl_s=a.home_ttl_s, home_idle_reset_s=a.home_idle_reset_s,
                client_api_key=client_api_key)
    rt.scheme = a.replicas_scheme
    rt.stall_s = a.stall_s
    rt.resume_cut = bool(a.resume_cut)
    rt.nonchat = nonchat_routes(package()) if PACKAGE.is_file() else frozenset()   # a bare-engine router: none
    _raise_nofile(65536)
    stop = threading.Event()
    threading.Thread(target=rt.poll, args=(stop,), daemon=True).start()
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    socketserver.ThreadingTCPServer.daemon_threads = True
    socketserver.ThreadingTCPServer.request_queue_size = 4096   # handle 1024+ simultaneous client bursts without SYN drops
    srv = socketserver.ThreadingTCPServer((a.host, a.port), make_handler(rt))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    stock_msg = (f"; {len(rt.stock_reps)} stock servers: {', '.join(r.url for r in rt.stock_reps)}"
                 if rt.stock_reps else "")
    say(f"router on {a.host}:{a.port}, policy {a.policy}, " + (f"servers from DNS {a.replicas_dns}" if dns else
        f"{len(rt.reps)} servers: {', '.join(r.url for r in rt.reps)}") + stock_msg)

    def on_term(signum, _f):
        rt.draining = True
        stop.set()
        rt.wake_poll()
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    while not stop.is_set():
        stop.wait(1)
    limit = float(os.environ.get("SERVE_DRAIN_S") or 120)
    t0 = time.time()
    while time.time() - t0 < limit:
        with rt.lock:
            if rt.open <= 0:
                break
        time.sleep(0.5)
    with rt.lock:
        open_left = rt.open
    say(f"router stopped ({open_left} requests still open)")
    srv.shutdown()
    close = getattr(srv, "server_close", None)
    if callable(close):
        close()
    with rt.lock:
        open_left = rt.open
    return 0 if open_left == 0 else 7


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
