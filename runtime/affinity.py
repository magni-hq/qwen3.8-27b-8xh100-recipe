"""Split-fleet routing (router --policy mode-affinity) and the per-mode replica planner.

A split fleet runs replicas in DIFFERENT modes at the same time (per-replica modes). Each
request goes to a replica whose mode suits it, so the fleet serves a mixed workload without ever switching:

- a request whose leading prompt blocks the router has SEEN before (a shared system prompt, an earlier turn) goes to
  the prefix-caching side, where its prefix is cached;
- a request with an unseen prefix goes to the default side (prefix caching off, the larger draft tree);
- within a side: the replica holding the longest matched history, else the least open;
- overflow: when the chosen side is busier than the other side by more than `overflow` open requests on its least
  loaded replica, the request crosses over (no side idles while the other queues).
With every replica in one mode the policy is plain least-open with prefix stickiness.

plan_counts / plan_map turn an observed mix into per-mode replica counts and a gpu -> mode map that moves as few
servers as possible (the supervisor rolls only the servers whose mode changes).
"""
from __future__ import annotations

from collections import OrderedDict
import math

PC = "prefix-caching"
DEFAULT = "default"


def _strict_int(v, name: str, lo: int = 0) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"{name} must be an int, got {type(v).__name__}")
    if v < lo:
        raise ValueError(f"{name} must be >= {lo}, got {v}")
    return v


def _finite_num(v, name: str, *, lo: float = 0.0, hi: float | None = None) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(v).__name__}")
    try:
        f = float(v)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite, got {v!r}") from exc
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {v!r}")
    if f < lo:
        raise ValueError(f"{name} must be >= {lo}, got {f}")
    if hi is not None and f > hi:
        raise ValueError(f"{name} must be <= {hi}, got {f}")
    return f


def _nonempty_str(v, name: str) -> str:
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"{name} must be a non-empty str")
    return v


def _validate_keys(keys) -> None:
    if not isinstance(keys, (list, tuple)) or not all(isinstance(x, str) for x in keys):
        raise ValueError("keys must be a list or tuple of str")


class Seen:
    """LRU memory of the first `lead` block keys of every prompt the router has routed."""

    def __init__(self, cap: int = 200_000, lead: int = 1):
        self.cap = _strict_int(cap, "cap", lo=1)
        self.lead = _strict_int(lead, "lead", lo=1)
        self.keys: OrderedDict[tuple, None] = OrderedDict()
        self.hits = self.misses = 0

    def check_and_add(self, keys: list[str]) -> bool:
        """True if this prompt's leading blocks were seen before; records them either way. A prompt shorter than
        `lead` blocks is never 'seen' (nothing worth caching)."""
        _validate_keys(keys)
        if len(keys) < self.lead:
            self.misses += 1
            return False
        k = tuple(keys[:self.lead])
        hit = k in self.keys
        self.keys[k] = None
        self.keys.move_to_end(k)
        while len(self.keys) > self.cap:
            self.keys.popitem(last=False)
        if hit:
            self.hits += 1
        else:
            self.misses += 1
        return hit

    def share(self) -> float:
        n = self.hits + self.misses
        return round(self.hits / n, 4) if n else 0.0


def _mode(r) -> str:
    m = getattr(r, "mode", None)
    return m if isinstance(m, str) and m.strip() else DEFAULT


def choose(live: list, keys: list[str], seen: Seen, overflow: int = 16, overflow_seen: int | None = None,
           pc_mode: str = PC, balance: int | None = 2):
    """live: ready replicas (objects with .open, .mode, .score(keys)), already rotated for ties. Returns
    (replica, why) with why in {'pc-seen', 'default-unseen', 'overflow', 'one-mode'}. overflow: the open-request gap
    that sends an UNSEEN request to the pc side (cheap: it only loses the larger draft tree); overflow_seen: the gap
    that sends a SEEN request to the default side (dear: a full prefill of its prefix); None = overflow. balance:
    within a side, only replicas at most this many open requests above the side's least loaded may win on history
    (the prefix policy's rule; None = history always wins)."""
    if not isinstance(live, (list, tuple)) or not live:
        raise ValueError("live must be a non-empty list or tuple")
    if not isinstance(seen, Seen):
        raise ValueError("seen must be a Seen instance")
    overflow = _strict_int(overflow, "overflow", lo=0)
    if overflow_seen is not None:
        overflow_seen = _strict_int(overflow_seen, "overflow_seen", lo=0)
    pc_mode = _nonempty_str(pc_mode, "pc_mode")
    if balance is not None:
        balance = _strict_int(balance, "balance", lo=0)
    for r in live:
        _strict_int(getattr(r, "open", None), "replica.open", lo=0)
        if not callable(getattr(r, "score", None)):
            raise ValueError("replica.score must be callable")
    hit = seen.check_and_add(keys)
    want_pc = hit
    side = [r for r in live if (_mode(r) == pc_mode) == want_pc]
    other = [r for r in live if (_mode(r) == pc_mode) != want_pc]
    if not side or not other:
        pool, why = (side or other), "one-mode"
        other = []
    else:
        pool, why = side, ("pc-seen" if want_pc else "default-unseen")
    low = min(r.open for r in pool)
    cand = pool if balance is None else [r for r in pool if r.open <= low + balance]
    scored = [(r, r.score(keys)) for r in cand]
    best, best_s = max(scored, key=lambda pair: (pair[1], -pair[0].open))
    if best_s <= 0:
        best = min(cand, key=lambda r: r.open)
    if other:
        alt = min(other, key=lambda r: r.open)
        gap = overflow if not want_pc or overflow_seen is None else overflow_seen
        if low - alt.open > gap:
            return alt, "overflow"
    return best, why


def plan_counts(n: int, rates: dict, cap: dict, step: float = 0.05) -> tuple[dict, float]:
    """Replicas per mode for n servers, with the predicted peak utilisation.

    rates: requests/s per class, {"seen": .., "unseen": ..} (Seen.share() x the arrival rate).
    cap: requests/s ONE server of a mode sustains on a class alone, {mode: {"seen": .., "unseen": ..}} (wsim closed
    loop or measured rows). Every split k = 0..n pc servers is tried (one-mode fleets included); within a split each
    class may be divided between the sides in `step` fractions (the router's overflow does that), and the split with
    the lowest peak utilisation wins (ties: fewer pc servers, i.e. the default launch). Returns ({mode: count}, rho)."""
    n = _strict_int(n, "n", lo=0)
    if not isinstance(rates, dict):
        raise ValueError("rates must be a dict")
    if not isinstance(cap, dict):
        raise ValueError("cap must be a dict")
    step = _finite_num(step, "step", lo=1e-3, hi=1.0)
    lam_s = _finite_num(rates.get("seen", 0.0), "rates['seen']", lo=0.0)
    lam_u = _finite_num(rates.get("unseen", 0.0), "rates['unseen']", lo=0.0)
    norm_cap: dict[str, dict[str, float]] = {}
    for m in (DEFAULT, PC):
        if m not in cap:
            norm_cap[m] = {}
            continue
        raw_c = cap[m]
        if not isinstance(raw_c, dict):
            raise ValueError(f"cap[{m!r}] must be a dict")
        norm_cap[m] = {}
        for cls in ("seen", "unseen"):
            if cls in raw_c:
                norm_cap[m][cls] = _finite_num(raw_c[cls], f"cap[{m!r}][{cls!r}]", lo=0.0)
    if n == 0:
        return {}, 0.0
    steps = int(1.0 / step)
    grid = [i * step for i in range(steps + 1) if i * step < 1.0 - 1e-12] + [1.0]

    def need(mode, xs, xu):                      # server-seconds per second this side must supply
        c = norm_cap[mode]
        t = 0.0
        for lam, x, cls in ((lam_s, xs, "seen"), (lam_u, xu, "unseen")):
            if lam * x > 0:
                t += lam * x / c[cls] if c.get(cls) else float("inf")
        return t

    best = None
    for k in range(n + 1):
        rho_k = float("inf")
        for xs in grid if 0 < k < n else [1.0 if k == n else 0.0]:
            for xu in grid if 0 < k < n else [1.0 if k == n else 0.0]:
                r = max(need(PC, xs, xu) / k if k else (0.0 if need(PC, xs, xu) == 0 else float("inf")),
                        need(DEFAULT, 1 - xs, 1 - xu) / (n - k) if n - k else
                        (0.0 if need(DEFAULT, 1 - xs, 1 - xu) == 0 else float("inf")))
                rho_k = min(rho_k, r)
        if best is None or rho_k < best[1] - 1e-9:
            best = (k, rho_k)
    k, rho = best
    counts = {m: c for m, c in ((DEFAULT, n - k), (PC, k)) if c}
    return counts, round(rho, 4)


def plan_map(current: dict, counts: dict) -> dict:
    """current: {gpu: mode now}. Returns {gpu: target mode} with the given counts, keeping every server already in a
    mode that is still short (fewest restarts); servers that must change are taken in gpu order."""
    if not isinstance(current, dict):
        raise ValueError("current must be a dict")
    if not isinstance(counts, dict):
        raise ValueError("counts must be a dict")
    want: dict[str, int] = {}
    for mode, cnt in counts.items():
        _nonempty_str(mode, "mode")
        want[mode] = _strict_int(cnt, f"counts[{mode!r}]", lo=0)
    if sum(want.values()) != len(current):
        raise ValueError(f"counts {counts} do not cover {len(current)} servers")
    out, free = {}, []
    for g in sorted(current, key=lambda k: (str(k), type(k).__qualname__)):
        m = current[g]
        if isinstance(m, str) and want.get(m, 0) > 0:
            out[g] = m
            want[m] -= 1
        else:
            free.append(g)
    for g in free:
        m = next(k for k in sorted(want) if want[k] > 0)
        out[g] = m
        want[m] -= 1
    return out
