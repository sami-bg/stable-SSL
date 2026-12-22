"""Execution stages of a ``PlanLoader`` that targets CUDA.

A CUDA loader splits every batch across two kinds of process so no worker ever creates a CUDA context:

* **CPU stage** (``torch.utils.data.DataLoader`` workers): planning, reads, CPU decode, and any op that cannot run on a
  GPU (a plain Python / PIL / numpy callable, ``Tokenize``, ...). It hands a :class:`StagedBatch` of CPU tensors to the
  main process through PyTorch's shared-memory IPC (pinned by its ``pin_memory`` thread).
* **CUDA stage** (the main process, one dedicated ``torch.cuda.Stream`` per loader, reused by every epoch):
  non-blocking host-to-device copy, GPU decode and view-stage fused views. :func:`prefetch_cuda` runs it one batch
  ahead of the consumer, so GPU decode and views overlap the consumer's compute on the default stream.
"""

from __future__ import annotations

import ctypes
import dataclasses
import itertools
import time
import weakref
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from ..pipeline.compose import Compose
from ..pipeline.node import Node, node_of, walk


WORKER_CUDA_MESSAGE = (
    "A DataLoader worker stage ({stage}) used CUDA. Workers are CPU-only so spawned / Slurm / DDP workers never "
    "create a CUDA context. Use workers=0 to run the whole pipeline in the main process, or place the CUDA op after "
    "every CPU-only op so it runs in the main-process CUDA stream stage."
)


def split_cpu_prefix(transform: Any) -> tuple[tuple[Node, ...], tuple[Node, ...]]:
    """Split a pipeline's top-level ops into ``(cpu_prefix, gpu_suffix)``.

    The prefix runs up to and including the last op that contains a ``cpu_only`` node (a plain callable that was not
    lowered to a native op, ``Tokenize``, ...). Every op after it can run on the GPU. Order is preserved, so the prefix
    always executes before the suffix.
    """
    node = node_of(transform)
    ops: tuple[Node, ...] = tuple(node.ops) if isinstance(node, Compose) else (node,)
    last = -1
    for i, op in enumerate(ops):
        if any(n.cpu_only for n in walk(op)):
            last = i
    return ops[: last + 1], ops[last + 1 :]


def hoist_window_ops(
    prefix: tuple[Node, ...], suffix: tuple[Node, ...]
) -> tuple[tuple[Node, ...], tuple[Node, ...]]:
    """Move the 1D windowing ops (``RandomCrop1D``, ``Pad1D``, ``TokenWindow``) that open ``suffix`` into
    the CPU prefix.

    Ragged series / audio / token columns must be cut to a common length before a fused kernel can stack the batch; the
    per-sample slice is cheap and shrinks the host-to-device copy, so the GPU stage starts from uniform windows.
    """
    from ..pipeline.ops import Op
    from ..pipeline.text import TokenWindow
    from ..pipeline.timeseries import Pad1D, RandomCrop1D

    window = (RandomCrop1D, Pad1D, TokenWindow)
    n = 0
    while (
        n < len(suffix) and isinstance(suffix[n], Op) and isinstance(suffix[n], window)
    ):
        n += 1
    return (*prefix, *suffix[:n]), suffix[n:]


def check_prefix_cuda_free(prefix: tuple[Node, ...], workers: int) -> None:
    """Raise when an op that needs CUDA would have to run inside a CPU worker (it precedes a CPU-only op)."""
    if workers <= 0:
        return
    for op in prefix:
        for n in walk(op):
            if n.requires_cuda:
                raise ValueError(
                    f"{n!r} requires CUDA but precedes a CPU-only op, so it would run inside a CPU DataLoader worker "
                    "(workers never create a CUDA context). Use workers=0, or order the pipeline so CUDA ops come "
                    "after every CPU-only op."
                )


def _map_leaves(
    obj: Any, is_leaf: Callable[[Any], bool], fn: Callable[[Any], Any]
) -> Any:
    if is_leaf(obj):
        return fn(obj)
    if isinstance(obj, _Slot):
        return obj
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.replace(
            obj,
            **{
                f.name: _map_leaves(getattr(obj, f.name), is_leaf, fn)
                for f in dataclasses.fields(obj)
            },
        )
    if isinstance(obj, Mapping):
        return {k: _map_leaves(v, is_leaf, fn) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_map_leaves(v, is_leaf, fn) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_map_leaves(v, is_leaf, fn) for v in obj)
    return obj


def map_tensors(obj: Any, fn: Callable[[Any], Any]) -> Any:
    """Apply ``fn`` to every ``torch.Tensor`` leaf of nested dicts / lists / tuples / dataclasses; others pass through."""
    import torch

    return _map_leaves(obj, lambda x: isinstance(x, torch.Tensor), fn)


def to_device(obj: Any, device: Any) -> Any:
    """Enqueue a non-blocking copy of every tensor leaf onto ``device`` (a no-op for tensors already there)."""
    return map_tensors(obj, lambda t: t.to(device, non_blocking=True))


def _has_cuda_tensor(obj: Any) -> bool:
    found = False

    def _probe(t: Any) -> Any:
        nonlocal found
        found = found or bool(t.is_cuda)
        return t

    map_tensors(obj, _probe)
    return found


def check_worker_stage_cpu(staged: StagedBatch, *, stage: str) -> None:
    """Fail loudly if a CPU worker stage touched CUDA (no-op in the main process, where ``workers=0`` may use it)."""
    import torch

    if torch.utils.data.get_worker_info() is None:
        return
    if torch.cuda.is_initialized() or any(
        _has_cuda_tensor(x)
        for x in (
            staged.batch,
            staged.src,
            staged.extras,
            staged.buf,
            staged.piece_start,
            staged.canvas,
            staged.views,
        )
    ):
        raise RuntimeError(WORKER_CUDA_MESSAGE.format(stage=stage))


@dataclass
class StagedBatch:
    """What a CPU worker hands the main-process CUDA stage (CPU tensors only, pinned by ``DataLoader(pin_memory=True)``).

    ``kind``:
      * ``"ready"``: ``batch`` is a finished CPU batch; the CUDA stage only copies it to the device.
      * ``"view"``: dataset-backed; ``src`` holds the stacked source tensors, ``params`` the drawn view-stage parameters and
        ``extras`` the collated passthrough columns. The CUDA stage runs the fused views.
      * ``"codec"``: codec-planned; ``plan`` plus the fetched compressed ``buf`` / ``piece_start`` (contiguous uint8 /
        int64 tensors). The CUDA stage runs GPU decode and the views. When the decode-stage entry has a CPU ``prepare``
        half, the worker ran it: ``canvas`` holds its result (offsets as tensors), ``plan`` is ``Plan.slim()`` and
        ``piece_start`` is empty, so the main process unpickles a few KB instead of every unit's arrays. ``views`` is the
        view-stage half of the same idea: every view's launch arrays packed into one buffer
        (:func:`stable_datasets.transforms.kernels.views.prepare_view_launches`), so the main process makes one host-to-device copy
        and no per-view parameter extraction.
      * ``"hybrid"``: codec-planned and decoded on the CPU; ``src["canvas"]`` is the padded pixel canvas after the CPU
        prefix, ``params`` its geometry and the drawn view-stage parameters. The CUDA stage runs the fused view.
    """

    kind: Literal["ready", "view", "codec", "hybrid"]
    index: int = 0
    batch: Any = None
    src: Any = None
    params: Any = None
    extras: Any = None
    plan: Any = None
    buf: Any = None
    piece_start: Any = None
    canvas: Any = None
    views: Any = None

    def pin_memory(self) -> StagedBatch:
        """Hook called by the ``DataLoader`` pin-memory thread."""

        def _pin(t: Any) -> Any:
            return t if t.is_cuda or t.is_pinned() else t.pin_memory()

        for name in ("batch", "src", "extras", "buf", "piece_start", "canvas", "views"):
            setattr(self, name, map_tensors(getattr(self, name), _pin))
        return self


# --------------------------------------------------------------------------------------------------------------
# One shared-memory handoff per batch
# --------------------------------------------------------------------------------------------------------------
COALESCE_BYTES = 1 << 20
_ALIGN = 16


@dataclass(frozen=True)
class _Slot:
    """Where a small tensor sits in a :class:`PackedStaged` buffer."""

    offset: int
    dtype: Any
    shape: tuple[int, ...]


@dataclass
class PackedStaged:
    """A :class:`StagedBatch` whose small tensors travel as ONE shared-memory buffer.

    PyTorch hands every tensor of a worker's batch to the main process through its own shared-memory file descriptor,
    and the receiver fetches each descriptor with a socket round trip to a thread of the sending worker (connect,
    authenticate, ``SCM_RIGHTS``) that has to win the worker's GIL. That costs about half a millisecond per tensor, in
    the one thread (the DataLoader pin-memory thread) that serves every worker, so a batch of a few dozen small tensors
    (per-table-group decode offsets, packed view parameters, ...) stalled the main process for 13 ms no matter how many
    workers or prefetched batches there were. A packed batch has one small-tensor buffer plus its few large tensors,
    so the handoff costs the same for any number of small tensors.

    ``staged`` holds :class:`_Slot` markers where the small tensors were; :meth:`unpack` puts back views of ``buf``.
    """

    staged: StagedBatch
    buf: Any

    def unpack(self) -> StagedBatch:
        import torch

        buf = self.buf

        def _view(slot: _Slot) -> Any:
            n = _numel(slot.shape) * torch.empty((), dtype=slot.dtype).element_size()
            return buf[slot.offset : slot.offset + n].view(slot.dtype).view(slot.shape)

        return _map_leaves(self.staged, lambda x: isinstance(x, _Slot), _view)

    def pin_memory(self) -> StagedBatch:
        """Hook called by the ``DataLoader`` pin-memory thread: pin the one buffer, then hand over the unpacked batch."""
        self.staged.pin_memory()
        if not self.buf.is_pinned():
            self.buf = self.buf.pin_memory()
        return self.unpack()


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def pack_staged(
    staged: StagedBatch, *, threshold: int = COALESCE_BYTES
) -> StagedBatch | PackedStaged:
    """``staged`` with every CPU tensor under ``threshold`` bytes moved into one buffer (see :class:`PackedStaged`).

    Only worth doing for a batch that crosses a process boundary, so a worker calls it and the main process (or a
    ``workers=0`` loader) never does. Larger tensors stay separate: they would cost a copy into the buffer.
    """
    import torch

    chunks: list[tuple[int, Any]] = []
    end = 0

    def _slot(t: Any) -> Any:
        nonlocal end
        if (
            t.is_cuda
            or t.requires_grad
            or not t.numel()
            or t.numel() * t.element_size() >= threshold
            or t.layout != torch.strided
        ):
            return t
        t = t.contiguous()
        end = -(-end // _ALIGN) * _ALIGN
        slot = _Slot(end, t.dtype, tuple(t.shape))
        chunks.append((end, t))
        end += t.numel() * t.element_size()
        return slot

    skeleton = map_tensors(staged, _slot)
    if not chunks:
        return staged
    buf = torch.zeros(-(-end // _ALIGN) * _ALIGN, dtype=torch.uint8)
    for off, t in chunks:
        if t.numel():
            buf[off : off + t.numel() * t.element_size()] = t.reshape(-1).view(
                torch.uint8
            )
    return PackedStaged(skeleton, buf)


def empty_bytes(n: int, *, pinned: bool) -> Any:
    """An uninitialised ``uint8`` tensor of ``n`` bytes for a fetch to read into, so the bytes need no further copy: shared
    memory when not ``pinned`` (a worker's batch then crosses to the main process by file descriptor), else pinned host
    memory when CUDA is there (the host-to-device copy then needs no staging copy; torch's pinned allocator keeps the
    block for the next batch once the copies out of it are done, so after warm-up this allocates nothing).
    """
    import torch

    if pinned:
        return torch.empty(n, dtype=torch.uint8, pin_memory=torch.cuda.is_available())
    storage = torch.UntypedStorage._new_shared(n)
    return torch.empty(0, dtype=torch.uint8).set_(storage, 0, (n,))


def unpack_staged(batch: Any) -> Any:
    """``batch`` as a :class:`StagedBatch` (a no-op unless it is still a :class:`PackedStaged` or :class:`RingStaged`)."""
    if isinstance(batch, (PackedStaged, RingStaged)):
        return batch.unpack()
    return batch


_RING_IDS = itertools.count(1)
_MAIN_RINGS: weakref.WeakValueDictionary[int, ShmRing] = weakref.WeakValueDictionary()
_CUDART_LIB: Any = None


def _cudart():
    """Load libcudart once in the main process for ``cudaHostRegister`` / ``cudaHostUnregister``."""
    global _CUDART_LIB
    if _CUDART_LIB is not None:
        return _CUDART_LIB
    for name in (
        "libcudart.so",
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so.11.0",
    ):
        try:
            lib = ctypes.CDLL(name)
            lib.cudaHostRegister.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_uint,
            ]
            lib.cudaHostRegister.restype = ctypes.c_int
            lib.cudaHostUnregister.argtypes = [ctypes.c_void_p]
            lib.cudaHostUnregister.restype = ctypes.c_int
            _CUDART_LIB = lib
            return lib
        except OSError:
            continue
    return None


class ShmRing:
    """Pre-allocated per-worker shared-memory ring buffer, CUDA-registered once in the main process.

    Eliminates per-batch ``/dev/shm`` file creation, worker-to-main file-descriptor passing, and main-process
    ``pin_memory`` copies across multi-worker CUDA loaders. Each worker ``w`` owns ``slots`` contiguous byte slices
    ``buf[w, s]`` guarded by a shared ``busy[w, s]`` flag: workers acquire a free slot, write tensors directly into it,
    and send a tiny tensor-free :class:`RingStaged` descriptor over the queue. The main process unpacks zero-copy
    CUDA-pinned views from its local mapping and releases ``busy[w, s]`` once the CUDA stream event completes.
    """

    def __init__(self, workers: int, slots: int, slot_bytes: int) -> None:
        import torch

        self.ring_id = next(_RING_IDS)
        self.workers = int(workers)
        self.slots = int(slots)
        self.slot_bytes = -(-int(slot_bytes) // 4096) * 4096
        total = self.workers * self.slots * self.slot_bytes
        storage = torch.UntypedStorage._new_shared(total)
        self.buf = torch.empty(0, dtype=torch.uint8).set_(
            storage, 0, (self.workers, self.slots, self.slot_bytes)
        )
        self.busy = torch.zeros(
            (self.workers, self.slots), dtype=torch.uint8
        ).share_memory_()
        self.closed = torch.zeros(1, dtype=torch.uint8).share_memory_()
        self.registered = False
        self._reg_ptr = 0
        self._reg_size = 0
        _MAIN_RINGS[self.ring_id] = self

    def __getstate__(self):
        return (
            self.ring_id,
            self.workers,
            self.slots,
            self.slot_bytes,
            self.buf,
            self.busy,
            self.closed,
        )

    def __setstate__(self, state):
        (
            self.ring_id,
            self.workers,
            self.slots,
            self.slot_bytes,
            self.buf,
            self.busy,
            self.closed,
        ) = state
        self.registered = False
        self._reg_ptr = 0
        self._reg_size = 0

    def register_cuda(self, device: Any) -> bool:
        """Page-lock and CUDA-register ``self.buf`` in the main process (never called in workers)."""
        import torch

        if self.registered:
            return True
        if not torch.cuda.is_available():
            return False
        lib = _cudart()
        if lib is None:
            return False
        dev = torch.device(device)
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        torch.cuda.init()
        # Fault pages into the main process before registration
        self.buf.zero_()
        ptr = int(self.buf.data_ptr())
        nbytes = int(self.buf.numel())
        rc = int(
            lib.cudaHostRegister(
                ctypes.c_void_p(ptr), ctypes.c_size_t(nbytes), ctypes.c_uint(0)
            )
        )
        if rc != 0:
            return False
        self.registered = True
        self._reg_ptr = ptr
        self._reg_size = nbytes
        return True

    def acquire(self, wid: int, seq: int) -> tuple[int, Any] | None:
        """Acquire slot ``seq % self.slots`` for worker ``wid``, spinning briefly while in flight on CUDA."""
        slot = seq % self.slots
        spins = 0
        while int(self.busy[wid, slot].item()) != 0:
            if int(self.closed[0].item()) != 0:
                return None
            spins += 1
            if spins < 64:
                time.sleep(0.0001)
            elif spins < 512:
                time.sleep(0.0005)
            else:
                time.sleep(0.002)
        if int(self.closed[0].item()) != 0:
            return None
        self.busy[wid, slot] = 1
        return slot, self.buf[wid, slot]

    def release(self, wid: int, slot: int) -> None:
        self.busy[wid, slot] = 0

    def mark_closed(self) -> None:
        self.closed[0] = 1

    def close(self) -> None:
        self.mark_closed()
        if self.registered and self._reg_ptr:
            lib = _cudart()
            if lib is not None:
                lib.cudaHostUnregister(ctypes.c_void_p(self._reg_ptr))
            self.registered = False
            self._reg_ptr = 0
            self._reg_size = 0
        _MAIN_RINGS.pop(self.ring_id, None)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class RingStaged:
    """Tensor-free IPC descriptor referencing a packed :class:`StagedBatch` inside a :class:`ShmRing` slot."""

    __slots__ = ("staged", "ring_id", "wid", "slot", "used", "_released")

    def __init__(
        self, staged: StagedBatch, ring_id: int, wid: int, slot: int, used: int
    ) -> None:
        self.staged = staged
        self.ring_id = ring_id
        self.wid = wid
        self.slot = slot
        self.used = used
        self._released = False

    def __getstate__(self):
        return (self.staged, self.ring_id, self.wid, self.slot, self.used)

    def __setstate__(self, state):
        self.staged, self.ring_id, self.wid, self.slot, self.used = state
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        ring = _MAIN_RINGS.get(self.ring_id)
        if ring is not None:
            ring.release(self.wid, self.slot)

    def __del__(self) -> None:
        if not getattr(self, "_released", True):
            ring = _MAIN_RINGS.get(self.ring_id)
            if ring is not None:
                ring.release(self.wid, self.slot)

    def _views(self, buf: Any) -> StagedBatch:
        import torch

        def _view(slot: _Slot) -> Any:
            n = _numel(slot.shape) * torch.empty((), dtype=slot.dtype).element_size()
            return buf[slot.offset : slot.offset + n].view(slot.dtype).view(slot.shape)

        return _map_leaves(self.staged, lambda x: isinstance(x, _Slot), _view)

    def unpack(self, ring: ShmRing | None = None) -> StagedBatch:
        import torch

        r = ring if ring is not None else _MAIN_RINGS.get(self.ring_id)
        if r is None:
            raise RuntimeError(f"ShmRing {self.ring_id} is closed or unavailable")
        src = r.buf[self.wid, self.slot]
        if r.registered:
            return self._views(src)
        copy = torch.empty(
            self.used, dtype=torch.uint8, pin_memory=torch.cuda.is_available()
        )
        if self.used:
            copy.copy_(src[: self.used])
        self.release()
        return self._views(copy)

    def pin_memory(self) -> StagedBatch:
        return self.unpack()


def pack_into_ring(
    staged: StagedBatch,
    ring: ShmRing,
    wid: int,
    slot: int,
    slot_buf: Any,
    *,
    pre_used: int = 0,
) -> RingStaged | PackedStaged | StagedBatch:
    """Pack every CPU tensor of ``staged`` into ``slot_buf`` (reusing any tensor already written into ``slot_buf`` in
    place). On overflow beyond ``len(slot_buf)``, detaches any aliased tensors, releases the slot, and falls back to
    :func:`pack_staged`.
    """
    import torch

    cap = len(slot_buf)
    slot_ptr = slot_buf.data_ptr()
    slot_end = slot_ptr + cap
    end = -(-pre_used // _ALIGN) * _ALIGN

    def _scan_aliased(t: Any) -> Any:
        nonlocal end
        if (
            not t.is_cuda
            and not t.requires_grad
            and t.layout == torch.strided
            and t.is_contiguous()
        ):
            nbytes = t.numel() * t.element_size()
            t_ptr = t.data_ptr()
            if nbytes and slot_ptr <= t_ptr and t_ptr + nbytes <= slot_end:
                end = max(end, -(-(t_ptr - slot_ptr + nbytes) // _ALIGN) * _ALIGN)
        return t

    map_tensors(staged, _scan_aliased)
    chunks: list[tuple[int, Any]] = []
    overflow = False

    def _slot(t: Any) -> Any:
        nonlocal end, overflow
        if t.is_cuda or t.requires_grad or t.layout != torch.strided:
            return t
        nbytes = t.numel() * t.element_size()
        if nbytes == 0:
            return _Slot(0, t.dtype, tuple(t.shape))
        t_ptr = t.data_ptr()
        if t.is_contiguous() and slot_ptr <= t_ptr and t_ptr + nbytes <= slot_end:
            off = t_ptr - slot_ptr
            end = max(end, -(-(off + nbytes) // _ALIGN) * _ALIGN)
            return _Slot(off, t.dtype, tuple(t.shape))
        t_c = t.contiguous()
        off = -(-end // _ALIGN) * _ALIGN
        if off + nbytes > cap:
            overflow = True
            return t
        end = off + nbytes
        chunks.append((off, t_c))
        return _Slot(off, t_c.dtype, tuple(t_c.shape))

    skeleton = map_tensors(staged, _slot)
    if overflow:

        def _detach(t: Any) -> Any:
            nbytes = t.numel() * t.element_size()
            if nbytes and slot_ptr <= t.data_ptr() < slot_end:
                return t.clone()
            return t

        detached = map_tensors(staged, _detach)
        ring.release(wid, slot)
        return pack_staged(detached)

    for off, t_c in chunks:
        slot_buf[off : off + t_c.numel() * t_c.element_size()] = t_c.reshape(-1).view(
            torch.uint8
        )
    return RingStaged(skeleton, ring.ring_id, wid, slot, end)


class _TorchCuda:
    """The ``torch.cuda`` surface :func:`prefetch_cuda` uses (injectable so stream ordering is testable without a GPU)."""

    @staticmethod
    def Stream(device: Any):
        import torch

        return torch.cuda.Stream(device=device)

    @staticmethod
    def Event():
        import torch

        return torch.cuda.Event()

    @staticmethod
    def stream(stream: Any):
        import torch

        return torch.cuda.stream(stream)

    @staticmethod
    def current_stream(device: Any):
        import torch

        return torch.cuda.current_stream(device)


# Shipped bytes per batch from which pin_ahead beats DataLoader(pin_memory=True)
# (A6000, 3-way A/B: 1.26x at 32 MB; below 16 MB the DataLoader pin thread wins or ties).
PIN_AHEAD_MIN_BYTES = 16 * 1024 * 1024


def pin_ahead(source: Iterator[Any], device: Any, *, threads: int = 3) -> Iterator[Any]:
    """``source``'s batches page-locked by ``threads`` threads in parallel, in order, ``threads`` batches ahead.

    ``DataLoader(pin_memory=True)`` has one thread that receives every worker's batch and copies it into page-locked
    memory, one batch at a time: receiving maps the worker's fresh shared memory (a page fault per 4 KB) and the copy
    reads it, so for a 32 MB batch that thread alone takes about 14 ms and caps the loader near 70 batches per second
    no matter how many workers run. Receiving stays in the caller's thread; the copies release the GIL and overlap.
    """
    from concurrent.futures import ThreadPoolExecutor

    import torch

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:  # set_device needs an index
        dev = torch.device("cuda", torch.cuda.current_device())
    pool = ThreadPoolExecutor(
        threads,
        thread_name_prefix="sds-pin",
        initializer=torch.cuda.set_device if dev.type == "cuda" else None,
        initargs=(dev,) if dev.type == "cuda" else (),
    )
    pending: deque[Any] = deque()
    try:
        for staged in source:
            pending.append(pool.submit(staged.pin_memory))
            if len(pending) >= threads:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _stream_for_record(stream: Any) -> Any:
    """``stream`` as a ``torch.Stream`` when it names one.

    ``Tensor.record_stream`` accepts a ``torch.Stream`` and raises ``RuntimeError: unknown parameter
    type`` on anything else. ``torch.cuda.Stream`` subclasses ``torch.Stream`` on a CUDA build, so it
    already qualifies; a stream that only exposes ``stream_id``, ``device_index`` and ``device_type``
    is rebuilt from those. An object without them (a CPU test double) is returned unchanged.

    Args:
        stream: A ``torch.Stream``, a ``torch.cuda.Stream``, or a stand-in with the same role.

    Returns:
        A ``torch.Stream`` when ``stream`` carries the three ids, otherwise ``stream`` itself.
    """
    import torch

    if type(stream) is torch.Stream:
        return stream
    stream_id = getattr(stream, "stream_id", None)
    device_index = getattr(stream, "device_index", None)
    device_type = getattr(stream, "device_type", None)
    if not (
        isinstance(stream_id, int)
        and isinstance(device_index, int)
        and isinstance(device_type, int)
    ):
        return stream
    return torch.Stream(
        stream_id=stream_id,
        device_index=device_index,
        device_type=device_type,
    )


def _record_stream(obj: Any, stream: Any) -> None:
    """Tell PyTorch's caching allocator that ``stream`` also reads every CUDA tensor in ``obj``.

    A real ``torch.Tensor`` is recorded only when ``stream`` is a ``torch.Stream``. Anything else
    (the CPU runtime's stand-in stream) makes ``Tensor.record_stream`` raise ``RuntimeError: unknown
    parameter type``. A tensor-like test double still receives the stream it was given.
    """
    import torch

    stream = _stream_for_record(stream)
    if hasattr(obj, "record_stream") and getattr(obj, "is_cuda", False):
        if not isinstance(obj, torch.Tensor) or isinstance(stream, torch.Stream):
            obj.record_stream(stream)
    elif isinstance(obj, Mapping):
        for v in obj.values():
            _record_stream(v, stream)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _record_stream(v, stream)


def prefetch_cuda(
    source: Iterator[StagedBatch],
    finish: Callable[[StagedBatch], Any],
    device: Any,
    *,
    runtime: Any = None,
    streams: dict[str, Any] | None = None,
    on_done: Callable[[], None] | None = None,
) -> Iterator[Any]:
    """Run ``finish`` (H2D + GPU decode + views) on a dedicated CUDA stream, one batch ahead of the consumer.

    ``streams`` is the owning loader's cache of loader streams (one per device): the stream is created on first use
    and then reused by every later call. The caching allocator keeps a separate block pool per stream, so a fresh
    stream per epoch would never reuse the previous epoch's cached blocks and the reserved pool would grow by the
    epoch's working set every ``iter()``. Without a cache a private stream lives for this call only.

    Batch ``k + 1`` is enqueued on the loader stream before batch ``k`` is yielded, so it runs while the consumer
    computes on the default stream. Before yielding, the consumer's current stream waits on the loader stream and every
    CUDA tensor is ``record_stream``-ed on it, so the caching allocator never reuses their memory early. Host buffers
    stay referenced until the stream's event for them completes (a non-blocking copy may still be reading them).

    ``on_done`` runs once the last batch has been yielded and the consumer asked for more: a check a decoder deferred
    past its final batch. It does not run when the iterator is closed early or an exception is propagating.
    """
    rt = _TorchCuda if runtime is None else runtime
    key = str(device)
    stream = None if streams is None else streams.get(key)
    if stream is None:
        stream = rt.Stream(device)
        if streams is not None:
            streams[key] = stream
    in_flight: deque[tuple[Any, Any]] = deque()

    def _release_one(item: Any) -> None:
        if isinstance(item, RingStaged):
            item.release()

    def _stage() -> Any:
        raw = next(source, None)
        if raw is None:
            return None
        staged = (
            unpack_staged(raw) if isinstance(raw, (PackedStaged, RingStaged)) else raw
        )
        try:
            with rt.stream(stream):
                out = finish(staged)
                done = rt.Event()
                done.record(stream)
        except BaseException:
            _release_one(raw)
            raise
        in_flight.append((done, raw))
        return out

    try:
        pending = _stage()
        while pending is not None:
            current = rt.current_stream(device)
            current.wait_stream(stream)
            _record_stream(pending, current)
            upcoming = _stage()
            while in_flight and in_flight[0][0].query():
                _, finished = in_flight.popleft()
                _release_one(finished)
            yield pending
            pending = upcoming
        if on_done is not None:
            on_done()
    finally:
        stream.synchronize()
        while in_flight:
            _, finished = in_flight.popleft()
            _release_one(finished)
