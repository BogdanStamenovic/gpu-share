"""Ask gpu-share for GPU room before loading a model.

Vendored copy of gpu-share's client/python/gpu_share.py (version 1). Edit the
original in the gpu-share repo and re-copy, not this file. Version 1 copies keep
working; version 2 adds reloadable= and busy(). Stdlib only, so it
drops into any venv.

    from gpu_share import gpu_lease

    with gpu_lease("news-clips", mib=1700, cls="batch") as lease:
        model = WhisperModel(..., device=lease.device)
        ...

Semantics:
- Blocks until the broker has made room (it may park or evict lower classes),
  up to wait_s. The lease is bound to this process and ends when the block
  exits, or when the process dies.
- No room within wait_s: raises GpuDenied, or with cpu_ok=True yields a lease
  with device "cpu" so the caller can run on the CPU instead.
- Broker unreachable (not installed, down): proceeds unmanaged with device
  "cuda" and says so once on stderr. A tool must never stop working because
  gpu-share is down.
- Already inside a lease (GPU_SHARE_LEASE set by `gpu-share run` or a parent):
  no second request; the parent's lease covers this process tree.

For a daemon that keeps a model loaded between requests, use acquire() when it
loads and release() when it unloads, rather than the context manager.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

VERSION = 2  # 2: reloadable leases and busy()
URL = os.environ.get("GPU_SHARE_URL", "http://127.0.0.1:11434")
CLASSES = ("interactive", "llm", "batch")

_warned = False


class GpuDenied(RuntimeError):
    """No GPU room within the wait."""


class Lease:
    def __init__(self, lease_id: str | None, device: str, managed: bool, reason: str = ""):
        self.id = lease_id
        self.device = device  # "cuda" or "cpu"
        self.managed = managed  # False: broker unreachable or nested; nothing to release
        self.reason = reason

    def release(self) -> None:
        if self.id:
            release(self.id)
            self.id = None

    def __enter__(self) -> "Lease":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


def _post(path: str, body: dict, timeout: float) -> tuple[int, dict]:
    req = urllib.request.Request(
        URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except ValueError:
            return e.code, {}


def _warn(msg: str) -> None:
    global _warned
    if not _warned:
        print(f"gpu-share: {msg}", file=sys.stderr)
        _warned = True


def acquire(
    name: str,
    mib: int,
    cls: str = "batch",
    *,
    wait_s: int | None = None,
    reclaim: str = "park",
    pid: int | None = None,
    yield_url: str | None = None,
    stop_cmd: str | None = None,
    unit: str | None = None,
    cpu_ok: bool = False,
    reloadable: bool = False,
) -> Lease:
    """Request room; returns a Lease. See the module docstring."""
    if cls not in CLASSES:
        raise ValueError(f"cls {cls!r}: want one of {CLASSES}")
    if os.environ.get("GPU_SHARE_DENIED"):
        return Lease(None, "cpu", False, "parent was refused GPU room")
    if os.environ.get("GPU_SHARE_LEASE"):
        return Lease(None, "cuda", False, "covered by the parent's lease")
    body = {"name": name, "mib": int(mib), "class": cls, "reclaim": reclaim, "pid": pid or os.getpid()}
    for k, v in (("wait_s", wait_s), ("yield_url", yield_url), ("stop_cmd", stop_cmd), ("unit", unit),
                 ("reloadable", reloadable)):
        if v:
            body[k] = v
    try:
        code, out = _post("/gpu-share/lease", body, timeout=(wait_s or 3600) + 30)
    except (OSError, ValueError) as e:
        _warn(f"broker at {URL} not reachable ({e}); using the GPU unmanaged")
        return Lease(None, "cuda", False, "broker unreachable")
    if code == 200:
        return Lease(out.get("lease"), "cuda", True)
    reason = out.get("reason") or out.get("error") or f"HTTP {code}"
    if code == 503:
        if cpu_ok:
            return Lease(None, "cpu", False, reason)
        raise GpuDenied(reason)
    if code == 404:
        # A broker from before leases: behave as if it were absent.
        _warn("broker has no lease endpoint (older gpu-share); using the GPU unmanaged")
        return Lease(None, "cuda", False, "broker without leases")
    raise ValueError(f"gpu-share refused the lease: {reason}")


def busy(lease_id: str, is_busy: bool) -> None:
    """Mark a reloadable lease's server busy (a request in progress) or done.

    An idle reloadable server yields to any admitted load; a busy one only to a
    higher class. Marks lapse 15 min after the last one, so a crashed client
    cannot pin it. Best effort: errors are ignored.
    """
    try:
        _post("/gpu-share/lease/busy", {"lease": lease_id, "busy": bool(is_busy)}, timeout=5)
    except (OSError, ValueError):
        pass


def release(lease_id: str) -> None:
    try:
        _post("/gpu-share/lease/release", {"lease": lease_id}, timeout=5)
    except (OSError, ValueError):
        pass  # the broker reaps a pid-bound lease when the process exits anyway


def gpu_lease(name: str, mib: int, cls: str = "batch", **kw) -> Lease:
    """Context manager form of acquire()."""
    return acquire(name, mib, cls, **kw)
