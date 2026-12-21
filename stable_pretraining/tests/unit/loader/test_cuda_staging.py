"""CUDA loader staging: ``pin_ahead``, packed worker handoffs, trailing-op staging buffers, prefetch/stream stability, and site-2 packed view launches."""

from __future__ import annotations

from stable_pretraining.data.loader import PlanLoader
import threading
import time
import numpy as np
import pytest
import torch
import stable_pretraining.data.pipeline as T
from stable_datasets.core.schema import Features, Series, Value
from stable_pretraining.data.loader import engine
from stable_pretraining.data.loader.stages import PIN_AHEAD_MIN_BYTES, pin_ahead
from stable_pretraining.tests.unit.loader.test_cuda_stages import _image_ds
from stable_pretraining.tests.unit.loader.test_plan_loader_unified import (
    _make_lance_dataset,
)
from stable_datasets.codecs.gpu_jpeg import CanvasGroup, CanvasPlan
from stable_datasets.codecs.video_decode import H264Batch, JpegClipBatch
from stable_pretraining.data.loader.stages import (
    PackedStaged,
    StagedBatch,
    empty_bytes,
    map_tensors,
    pack_staged,
    pin_ahead,
)
import dataclasses
from stable_pretraining.data.loader._batches import (
    PlanBatches,
    make_control,
    worker_init,
)
from stable_pretraining.data.loader.stages import (
    COALESCE_BYTES,
    PackedStaged,
    StagedBatch,
    map_tensors,
    pack_staged,
    unpack_staged,
)
from stable_pretraining.tests.unit.loader.test_cuda_stages import _jpeg_planner_with
from stable_pretraining.data.loader.engine import prepare_site2
from stable_pretraining.data.pipeline.kernels import run_trailing_ops
from stable_pretraining.data.pipeline.kernels.trailing import (
    stage_trailing,
    trailing_arrays,
)
from stable_pretraining.data.pipeline.kernels.views import runners
from stable_pretraining.data.pipeline.ops._pixel import block_images
from stable_pretraining.data.pipeline.ops.base import CPU_BLOCK_BYTES
import pickle
import subprocess
import sys
import textwrap
from stable_pretraining.data.loader._batches import PlanBatches, make_control
from stable_pretraining.data.loader.engine import (
    _select_site1_decode,
    fetch_batch_bytes,
)
from stable_pretraining.data.loader.plan import decode_plan_canvas, prepare_decode
from stable_pretraining.data.loader.stages import StagedBatch, prefetch_cuda
from stable_pretraining.tests.unit.loader.test_cuda_stages import (
    FakeCuda,
    _fused_tf,
    _image_ds,
    _jpeg_planner_with,
)
from stable_pretraining.data.loader.engine import (
    _select_site1_decode,
    _select_site2_view,
    fetch_batch_bytes,
    prepare_site2,
)
from stable_pretraining.data.loader.stages import map_tensors
from stable_pretraining.tests.unit.loader.test_cuda_stages import (
    _image_ds,
    _jpeg_planner_with,
)
from stable_pretraining.data.pipeline.kernels.views import (
    PackedViews,
    execute,
    kernels,
    prepare_view_launches,
    runners,
)
from stable_pretraining.data.pipeline.kernels.views.launch import pack_launches


class _Item:
    seen: set[str] = set()

    def __init__(self, i, delay=0.0):
        self.i, self.delay = i, delay

    def pin_memory(self):
        time.sleep(self.delay)
        _Item.seen.add(threading.current_thread().name)
        return self


def test_batches_come_out_in_order_pinned_on_several_threads_and_the_copies_overlap():
    _Item.seen = set()
    t0 = time.perf_counter()
    out = list(
        pin_ahead(iter([_Item(i, delay=0.05) for i in range(9)]), "cpu", threads=3)
    )
    assert time.perf_counter() - t0 < 9 * 0.05 * 0.6
    assert [x.i for x in out] == list(range(9))
    assert len(_Item.seen) == 3 and all(n.startswith("sds-pin") for n in _Item.seen)


def test_empty_short_and_failing_sources():
    assert list(pin_ahead(iter([]), "cpu")) == []
    assert [x.i for x in pin_ahead(iter([_Item(0)]), "cpu", threads=3)] == [0]

    class Bad(_Item):
        def pin_memory(self):
            raise RuntimeError("no memory")

    with pytest.raises(RuntimeError, match="no memory"):
        list(pin_ahead(iter([_Item(0), Bad(1), _Item(2)]), "cpu", threads=2))


def test_closing_the_stream_stops_its_threads():
    stream = pin_ahead(iter([_Item(i) for i in range(50)]), "cpu", threads=2)
    next(stream)
    stream.close()
    assert not [t for t in threading.enumerate() if t.name.startswith("sds-pin")]


def test_a_bare_cuda_device_is_resolved_to_the_current_device(monkeypatch):
    chosen = []
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: chosen.append(device))
    assert [
        x.i for x in pin_ahead(iter([_Item(i) for i in range(4)]), "cuda", threads=2)
    ] == [0, 1, 2, 3]
    assert chosen and set(chosen) == {torch.device("cuda", 3)}
    chosen.clear()
    assert (
        len(list(pin_ahead(iter([_Item(0)]), torch.device("cuda", 1), threads=1))) == 1
    )
    assert set(chosen) == {torch.device("cuda", 1)}


@pytest.fixture
def cuda_pinning(monkeypatch):
    """A CPU host that looks CUDA-capable for the pinning decision; ``pin_ahead`` calls are recorded."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    calls = []
    real = engine.pin_ahead

    def spy(source, device, **kw):
        calls.append(device)
        return real(source, "cpu", **kw)

    monkeypatch.setattr(engine, "pin_ahead", spy)
    return calls


def _wide_ds(tmp_path, n=8, steps=4200, channels=8, dtype="float32"):
    features = Features({"series": Series(dtype=dtype), "label": Value("int64")})
    rng = np.random.default_rng(0)
    rows = [
        {"series": rng.standard_normal((steps, channels)).astype(dtype), "label": i % 3}
        for i in range(n)
    ]
    return _make_lance_dataset(tmp_path, features, rows)


def _eeg_tf(window=4096, mask=False):
    return T.Compose(
        T.RandomCrop1D(window),
        T.NanFill(0.0),
        T.InstanceNorm1D(),
        *([T.PatchMask1D(16, keep_ratio=0.25, mask_target="keep_idx")] if mask else []),
        warn_fusion_breaks=False,
    )


def _series_loader(ds, tf, batch, **kw):
    return PlanLoader.from_dataset(
        ds,
        batch,
        transforms=tf,
        device="cuda",
        workers=0,
        columns=["series", "label"],
        **kw,
    )


@pytest.fixture(autouse=True)
def _index_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SDS_INDEX_DIR", str(tmp_path / "index"))


def test_images_use_the_data_loaders_pin_thread(tmp_path, cuda_pinning):
    ds = _image_ds(tmp_path, n=8, size=24)
    loader = PlanLoader.from_dataset(
        ds,
        4,
        transforms=T.Compose(T.Flip(p=0.5)),
        device="cuda",
        workers=0,
        warn_fusion_breaks=False,
    )
    assert (
        loader.pin_memory
        and not loader._pin_ahead()
        and loader._shipped_batch_bytes() == 0
    )
    assert loader._build_data_loader().pin_memory is True
    assert cuda_pinning == []


@pytest.mark.usefixtures("fake_cuda")
def test_a_dense_eeg_batch_of_16_mb_or_more_uses_pin_ahead_and_not_the_data_loader(
    tmp_path, cuda_pinning, monkeypatch
):
    from stable_datasets.storage import series_pack

    monkeypatch.setattr(
        torch.Tensor, "pin_memory", lambda self, *a, **k: self
    )  # no page-locked pool on this host
    real = series_pack.handoff_empty
    monkeypatch.setattr(
        series_pack,
        "handoff_empty",
        lambda shape, dtype, *, pin=False, share=True: real(shape, dtype),
    )
    ds = _wide_ds(tmp_path)
    loader = _series_loader(ds, _eeg_tf(), 256)
    assert (
        loader._shipped_batch_bytes() == 256 * 4096 * 8 * 4 == 2 * PIN_AHEAD_MIN_BYTES
    )
    assert loader._pin_ahead()
    assert loader._build_data_loader().pin_memory is False
    list(zip(range(1), loader))  # the stream pins through pin_ahead
    loader.close()
    assert len(cuda_pinning) == 1 and cuda_pinning[0].type == "cuda"


@pytest.mark.parametrize(
    "batch, mask, ahead", [(127, False, False), (128, False, True), (256, True, False)]
)
def test_the_threshold_is_16_mb_of_shipped_bytes_and_masks_ship_kept_patches_only(
    tmp_path, cuda_pinning, batch, mask, ahead
):
    loader = _series_loader(_wide_ds(tmp_path), _eeg_tf(mask=mask), batch)
    assert (loader._shipped_batch_bytes() >= PIN_AHEAD_MIN_BYTES) is ahead
    assert loader._pin_ahead() is ahead
    assert loader._build_data_loader().pin_memory is (not ahead)


def test_without_pin_memory_nothing_pins(tmp_path, cuda_pinning):
    loader = _series_loader(_wide_ds(tmp_path), _eeg_tf(), 256, pin_memory=False)
    assert not loader._pin_ahead() and loader._build_data_loader().pin_memory is False


@pytest.fixture
def fake_pinning(monkeypatch):
    """``Tensor.pin_memory`` copies and remembers the copy's storage; ``is_pinned`` looks it up."""
    pinned: set[int] = set()
    copies: list[int] = []

    def key(t):
        return t.untyped_storage().data_ptr()

    def pin_memory(self, *a, **k):
        out = self.clone()
        pinned.add(key(out))
        copies.append(self.numel())
        return out

    monkeypatch.setattr(torch.Tensor, "pin_memory", pin_memory)
    monkeypatch.setattr(
        torch.Tensor, "is_pinned", lambda self, *a, **k: key(self) in pinned
    )
    return pinned, copies


def _canvas_plan(n=2):
    groups = tuple(
        CanvasGroup(
            key=bytes([g]),
            header=b"\xff\xd8",
            scale=1,
            mh_s=8,
            mw_s=8,
            ch=3,
            buf_off=np.arange(n, dtype=np.int64) + g,
            buf_len=np.full(n, 5, np.int64),
            out_off=np.arange(n, dtype=np.int64) * 64,
        )
        for g in range(2)
    )
    return CanvasPlan(
        shape=(n, 16, 16, 3),
        origins=np.zeros((n, 2), np.int64),
        boxes=np.zeros((n, 4), np.int64),
        channels=np.full(n, 3, np.int64),
        scales=np.ones(n, np.int64),
        full_shapes=np.full((n, 2), 16, np.int64),
        groups=groups,
    )


def _h264(n=2):
    return H264Batch(
        np.arange(n * 4 * 4, dtype=np.int32).reshape(-1, 4),
        (4, 4, 0),
        np.arange(n * 3, dtype=np.int32).reshape(n, 3),
        np.ones((n, 8), np.int32),
    ).to_tensors()


def _volume_bytes(i):
    buf = empty_bytes(1 << 20, pinned=False)  # a worker's batch: shared memory
    buf.view(torch.uint8)[:] = i % 251
    return StagedBatch(
        "codec",
        index=i,
        plan={"slim": i},
        buf=buf,
        piece_start=torch.arange(8, dtype=torch.int64) + i,
    )


def _jpeg_clips(i):
    buf = torch.full((1 << 20,), i % 251, dtype=torch.uint8)
    return StagedBatch(
        "codec",
        index=i,
        plan={"slim": i},
        buf=buf,
        piece_start=torch.zeros(0, dtype=torch.int64),
        canvas=JpegClipBatch(_canvas_plan().to_tensors()),
        views=torch.arange(32, dtype=torch.int32) + i,
    )


def _h264_clips(i):
    buf = torch.full((1 << 20,), i % 251, dtype=torch.uint8)
    return StagedBatch(
        "codec",
        index=i,
        plan={"slim": i},
        buf=buf,
        piece_start=torch.zeros(0, dtype=torch.int64),
        canvas=_h264(),
        views=torch.arange(32, dtype=torch.int32) + i,
    )


def _view_batch(i):
    return StagedBatch(
        "view",
        index=i,
        src={
            "image": torch.full((4, 3, 8, 8), i % 251, dtype=torch.uint8),
            "mask": torch.ones(4, 2, 2),
        },
        params=[{"start": np.arange(4)}],
        extras={"label": torch.arange(4) + i},
    )


def _hybrid_batch(i):
    return StagedBatch(
        "hybrid",
        index=i,
        src={"canvas": torch.full((4, 16, 16, 3), i % 251, dtype=torch.uint8)},
        params=[{"boxes": np.zeros((4, 4), np.int64)}],
        extras={"sample_idx": torch.arange(4) + i},
    )


def _tensors(obj):
    out = []
    map_tensors(obj, lambda t: out.append(t) or t)
    return out


MAKERS = [_volume_bytes, _jpeg_clips, _h264_clips, _view_batch, _hybrid_batch]


@pytest.mark.parametrize("make", MAKERS, ids=lambda m: m.__name__.strip("_"))
def test_every_tensor_of_a_staged_batch_is_pinned_and_unchanged_plain_or_packed(
    fake_pinning, make
):
    pinned, _ = fake_pinning
    for packed in (False, True):
        want, got = make(3), make(3)
        if packed:
            got = pack_staged(got)
            assert isinstance(got, PackedStaged), (
                "the small tensors travel as one buffer"
            )
        out = got.pin_memory()
        assert isinstance(out, StagedBatch) and out.kind == want.kind and out.index == 3
        tensors = _tensors(out)
        assert tensors and all(
            t.untyped_storage().data_ptr() in pinned for t in tensors
        )
        assert not any(t.is_cuda for t in tensors)
        for a, b in zip(_tensors(want), tensors):
            assert a.dtype == b.dtype and torch.equal(a, b)


def test_staging_that_is_already_pinned_is_not_copied_again(fake_pinning, monkeypatch):
    pinned, copies = fake_pinning
    buf = torch.empty(1 << 20, dtype=torch.uint8)
    pinned.add(
        buf.untyped_storage().data_ptr()
    )  # workers=0: empty_bytes(pinned=True) read the chunks into it
    staged = StagedBatch(
        "codec", plan=None, buf=buf, piece_start=torch.zeros(4, dtype=torch.int64)
    )
    out = staged.pin_memory()
    assert out.buf.untyped_storage().data_ptr() == buf.untyped_storage().data_ptr()
    assert copies == [4], "only the 4-element piece table was copied"


def test_pin_ahead_streams_the_three_kinds_in_order_with_workers_style_packing(
    fake_pinning,
):
    pinned, _ = fake_pinning
    items = []
    for i in range(9):
        staged = [_volume_bytes(i), _jpeg_clips(i), _h264_clips(i)][i % 3]
        items.append(pack_staged(staged) if i % 2 else staged)
    out = list(pin_ahead(iter(items), "cpu", threads=3))
    assert [o.index for o in out] == list(range(9))
    for o in out:
        assert all(t.untyped_storage().data_ptr() in pinned for t in _tensors(o))
        assert int(o.buf[0]) == o.index % 251, "the bytes survived the threaded copy"
        if isinstance(o.canvas, JpegClipBatch):
            assert all(
                isinstance(g.buf_off, torch.Tensor) for g in o.canvas.frames.groups
            )


@dataclasses.dataclass
class _Groups:
    offs: list


def _staged(big_bytes=COALESCE_BYTES + 8):
    g = np.random.default_rng(0)
    return StagedBatch(
        "codec",
        index=3,
        plan="a plan",
        buf=torch.from_numpy(g.integers(0, 255, big_bytes, dtype=np.uint8)),
        piece_start=torch.zeros(0, dtype=torch.int64),
        canvas=_Groups([torch.arange(5, dtype=torch.int64) + i for i in range(9)]),
        views={
            "buf": torch.from_numpy(g.random(37).astype(np.float32)),
            "flag": torch.tensor([True, False, True]),
        },
        extras={
            "note": "text",
            "n": 4,
            "x": torch.arange(6, dtype=torch.int32).view(2, 3).t(),
        },
    )


def _tensors(obj):
    out = []
    map_tensors(obj, lambda t: out.append(t) or t)
    return out


def test_pack_moves_every_small_tensor_into_one_buffer_and_unpack_restores_them():
    staged = _staged()
    before = _tensors(staged)
    packed = pack_staged(staged)
    assert isinstance(packed, PackedStaged)
    shipped = _tensors(packed.staged) + [packed.buf]
    assert len(before) == 14
    big = [t for t in before if t.numel() * t.element_size() >= COALESCE_BYTES]
    assert (
        len(shipped) == len(big) + 1 + 1
    )  # the large tensor, the empty piece_start, one small-tensor buffer
    got = unpack_staged(packed)
    assert (
        isinstance(got, StagedBatch)
        and got.kind == "codec"
        and got.index == 3
        and got.plan == "a plan"
    )
    assert got.extras["note"] == "text" and got.extras["n"] == 4
    for a, b in zip(_tensors(staged), _tensors(got)):
        assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    small = [
        t
        for t in _tensors(got)
        if t.numel() * t.element_size() < COALESCE_BYTES and t.numel()
    ]
    assert len({t.untyped_storage().data_ptr() for t in small}) == 1
    assert all(
        t.data_ptr() % t.element_size() == 0 for t in _tensors(got) if t.numel()
    ), "aligned for every dtype"


def test_pack_leaves_a_batch_without_small_tensors_alone():
    staged = StagedBatch(
        "ready", batch={"image": torch.zeros(COALESCE_BYTES, dtype=torch.uint8), "n": 1}
    )
    assert pack_staged(staged) is staged
    assert unpack_staged(staged) is staged


def test_pin_memory_pins_one_small_buffer_and_each_large_tensor(monkeypatch):
    pinned: list[int] = []
    monkeypatch.setattr(
        torch.Tensor,
        "is_pinned",
        lambda self: self.untyped_storage().data_ptr() in pinned,
    )

    def _pin(self):
        out = self.clone()
        pinned.append(out.untyped_storage().data_ptr())
        return out

    monkeypatch.setattr(torch.Tensor, "pin_memory", _pin)
    packed = pack_staged(_staged())
    got = packed.pin_memory()
    assert isinstance(got, StagedBatch)
    assert (
        len([p for p in pinned if p]) == 2
    )  # the large tensor and the small-tensor buffer; the unpacked views are not pinned again
    for t in _tensors(got):
        if t.numel():
            assert t.untyped_storage().data_ptr() in pinned


def _spec(planner, source, loader, stage):
    return PlanBatches(
        planner, source, 4, 55, make_control(0, 0, 5, shared=False), loader.key, False, False, 0,
        "torch", None, stage, None, loader.fused_views,
    )  # fmt: skip


@pytest.mark.parametrize("workers", [0, 2])
def test_loader_batches_cross_the_process_boundary_as_one_small_buffer(
    tmp_path, fake_cuda, workers
):  # noqa: F811
    tf = T.MultiView(
        {
            "g": T.Compose(
                T.RandomResizedCrop(32, scale=(0.4, 1.0)), T.Flip(p=0.5), T.Normalize()
            ),
            "l": T.Compose(T.RandomResizedCrop(16, scale=(0.1, 0.4)), T.Normalize()),
        }
    )
    planner, source = _jpeg_planner_with(tmp_path, tf)
    loader = PlanLoader(
        planner,
        source,
        batch_size=4,
        seed=55,
        device="cuda",
        workers=0,
        pin_memory=False,
    )
    assert loader.codec_stage == "bytes"
    local = list(_spec(planner, source, loader, "bytes"))
    assert all(
        isinstance(s, StagedBatch) for s in local
    )  # nothing is packed without a process boundary
    n_local = len(_tensors(local[0]))
    assert n_local >= 5

    received = list(
        torch.utils.data.DataLoader(
            _spec(planner, source, loader, "bytes"),
            batch_size=None,
            num_workers=workers,
            multiprocessing_context="spawn" if workers else None,
            worker_init_fn=worker_init if workers else None,
        )
    )
    assert len(received) == len(local)
    for r, want in zip(received, local):
        assert isinstance(r, PackedStaged) == bool(workers)
        shipped = _tensors(r.staged) + [r.buf] if workers else _tensors(r)
        assert len(shipped) <= 3 if workers else len(shipped) == n_local
        got = unpack_staged(r)
        for a, b in zip(_tensors(want), _tensors(got)):
            assert torch.equal(a, b)
        assert got.index == want.index
    loader.close()


B = 6


def _ops():
    return [
        T.ColorJitter(0.4, 0.4, 0.4, 0.1, p=0.8, gray_p=0.3),
        T.Grayscale(p=0.5),
        T.Solarize(0.5, p=0.5),
        T.GaussianBlur(5, p=0.5),
        T.Flip(p=0.5),
        T.Normalize(),
    ]


def _params(ops, seed=3):
    rng = np.random.default_rng(seed)
    shapes = np.full((B, 2), 16)
    return [op.draw(rng, shapes) for op in ops]


def _x(dtype):
    g = torch.Generator().manual_seed(0)
    x = torch.rand(B, 3, 16, 16, generator=g)
    return (x * 255).to(torch.uint8) if dtype == torch.uint8 else x


@pytest.mark.parametrize("dtype, seed", [(torch.float32, 3), (torch.uint8, 4)])
def test_staged_trailing_ops_equal_per_op_uploads(dtype, seed):
    ops = _ops()
    params = _params(ops, seed)
    x = _x(dtype)
    plain = run_trailing_ops(ops, params, x, staged={})
    staged = stage_trailing(trailing_arrays(ops, params), "cpu")
    assert staged
    got = run_trailing_ops(ops, params, x, staged=staged)
    assert got.dtype == plain.dtype and torch.equal(got, plain)


@pytest.mark.parametrize("dtype", [torch.float32, torch.uint8])
def test_a_cpu_chain_runs_chunk_by_chunk_into_one_output_and_matches_per_sample(dtype):
    ops = [
        T.RandAugment(2, 9),
        T.GaussianNoise(0.1, clip=True, time_axis=None),
        T.Normalize(),
        T.RandomErasing(0.5),
    ]
    b, side = (
        7,
        160,
    )  # 3 * 160 * 160 float32 pixels is 307 KB: three images to a 1 MiB chunk, so chunks of 3, 3 and 1
    rng = np.random.default_rng(1)
    params = [op.draw(rng, np.full((b, 2), side)) for op in ops]
    x = (
        torch.rand(b, 3, side, side, generator=torch.Generator().manual_seed(2)) * 255
    ).to(torch.uint8)
    x = x if dtype == torch.uint8 else x.float().div(255)
    assert 1 < block_images(x, CPU_BLOCK_BYTES) < b
    got = run_trailing_ops(ops, params, x, staged={})
    assert (
        got.shape == (b, 3, side, side)
        and got.dtype == torch.float32
        and got.data_ptr() != x.data_ptr()
    )
    for i in range(b):
        want = x[i]
        for op, p in zip(ops, params):
            want = op.apply(want, p, i)
        assert torch.allclose(got[i], want, rtol=0, atol=1e-4), i


def test_blur_stages_its_active_index_only_when_some_but_not_all_samples_blur():
    blur = T.GaussianBlur(5, p=0.5)
    some = {"sigma": np.array([0.0, 1.2, 0.0, 0.8], dtype=np.float32)}
    assert "active_idx" in blur.device_arrays(some)
    np.testing.assert_array_equal(blur.device_arrays(some)["active_idx"], [1, 3])
    assert "active_idx" not in blur.device_arrays({"sigma": np.ones(4, np.float32)})
    assert "active_idx" not in blur.device_arrays({"sigma": np.zeros(4, np.float32)})
    x = _x(torch.float32)[:4]
    got = run_trailing_ops(
        [blur], [some], x, staged=stage_trailing(trailing_arrays([blur], [some]), "cpu")
    )
    assert torch.equal(got, run_trailing_ops([blur], [some], x, staged={}))
    assert torch.equal(got[0], x[0]) and not torch.equal(got[1], x[1])


@pytest.fixture
def count_host_tensors(monkeypatch):
    counts = {"n": 0}
    for name in ("as_tensor", "tensor"):
        orig = getattr(torch, name)

        def counted(*a, _orig=orig, **kw):
            counts["n"] += 1
            return _orig(*a, **kw)

        monkeypatch.setattr(torch, name, counted)
    return counts


def test_a_staged_trailing_chain_makes_no_host_tensor(count_host_tensors):
    ops = _ops()
    params = _params(ops)
    x = _x(torch.float32)
    staged = stage_trailing(trailing_arrays(ops, params), "cpu")
    run_trailing_ops(ops, params, x, staged=staged)  # warm the cached constants
    count_host_tensors["n"] = 0
    run_trailing_ops(ops, params, x, staged=staged)
    assert count_host_tensors["n"] == 0
    run_trailing_ops(ops, params, x, staged={})
    assert count_host_tensors["n"] >= 6  # the same chain uploaded array by array


def test_worker_packed_launches_carry_every_branch_trailing_arrays(
    tmp_path, fake_triton, monkeypatch
):  # noqa: F811
    _, counts = fake_triton
    tf = CHAINS["multiview"]()
    planner, plan, canvas, params, prepared, view_plan = _canvas_and_params(
        tmp_path, tf, "1/1"
    )
    launches = prepare_site2(plan, planner, prepared, view_plan)
    seen = []
    monkeypatch.setattr(
        runners,
        "run_trailing_ops",
        lambda ops, params, x, **kw: seen.append((ops, params, kw)) or x,
    )
    counts["host_tensors"] = 0
    _run(canvas, view_plan, params, plan, launches=launches)
    assert counts["host_tensors"] == 0
    with_trailing = [i for i, b in enumerate(view_plan.branches) if b.trailing_indices]
    assert with_trailing and len(seen) == len(with_trailing)
    assert all(kw["staged"] is not None for _, _, kw in seen)
    for i, (ops, p, kw) in zip(with_trailing, seen):
        want = trailing_arrays(ops, p)
        assert kw["staged"].keys() == want.keys() == launches.launch(i).trailing.keys()
        for j, named in want.items():
            assert kw["staged"][j].keys() == named.keys()
            for name, a in named.items():
                np.testing.assert_array_equal(kw["staged"][j][name].numpy(), a)
    assert any("sigma" in named for _, _, kw in seen for named in kw["staged"].values())


@pytest.mark.parametrize(
    "op",
    [
        T.GaussianNoise(std=0.3, p=0.7),
        T.RandomScale(scale=(0.5, 1.5), p=0.7, per_channel=True),
        T.RandomGain(gain_db=(-6.0, 6.0), p=0.7),
    ],
    ids=lambda op: type(op).__name__ + str(getattr(op, "per_channel", "")),
)
def test_whole_batch_ops_read_staged_parameters_and_match_plain_uploads(
    op, count_host_tensors
):
    from stable_pretraining.data.pipeline.kernels.trailing import apply_staged
    from stable_pretraining.data.pipeline.ops import staged_params

    rng = np.random.default_rng(1)
    params = op.draw(rng, np.full((B, 1), 40))
    xs = torch.randn(B, 40, 3)
    plain = op.apply_batch_tensor(xs, params)
    assert torch.equal(apply_staged(op, xs, params), plain)  # CPU: passthrough
    arrays = op.device_arrays(params)
    assert arrays
    staged = stage_trailing({0: arrays}, "cpu")[0]
    with staged_params(staged):
        count_host_tensors["n"] = 0
        got = op.apply_batch_tensor(xs, params)
    assert count_host_tensors["n"] == 0 and torch.equal(got, plain)


def test_prefetch_reuses_a_caller_owned_stream_across_iterations():
    rt, streams = FakeCuda(), {}
    for _ in range(3):
        source = iter([StagedBatch("ready", index=i) for i in range(2)])
        assert (
            len(
                list(
                    prefetch_cuda(
                        source, lambda s: s, "cuda:0", runtime=rt, streams=streams
                    )
                )
            )
            == 2
        )
    assert rt.streams_created == 1 and list(streams) == ["cuda:0"]
    list(prefetch_cuda(iter(()), lambda s: s, "cuda:1", runtime=rt, streams=streams))
    assert rt.streams_created == 2 and sorted(streams) == ["cuda:0", "cuda:1"]
    for _ in range(2):
        list(prefetch_cuda(iter(()), lambda s: s, "cuda", runtime=rt))
    assert rt.streams_created == 4


def test_dataset_loader_makes_one_cuda_stream_over_epochs_and_early_breaks(
    tmp_path, fake_cuda
):  # noqa: F811
    ds = _image_ds(tmp_path, n=16)
    loader = PlanLoader.from_dataset(
        ds, 4, transforms=_fused_tf(), device="cuda", workers=0, pin_memory=False
    )
    for _ in range(3):
        assert len(list(loader)) == 4
        for i, _batch in enumerate(loader):
            if i == 1:
                break
    assert fake_cuda.streams_created == 1
    assert len(loader._cuda_streams) == 1
    loader.close()
    assert fake_cuda.log[-1] == "sync loader"


def test_codec_loader_makes_one_cuda_stream_over_epochs(tmp_path, fake_cuda):  # noqa: F811
    tf = T.Compose(
        T.RandomResizedCrop(32, scale=(0.25, 0.75)), T.Flip(p=0.5), T.Normalize()
    )
    planner, source = _jpeg_planner_with(tmp_path, tf)
    loader = PlanLoader(
        planner,
        source,
        batch_size=4,
        seed=55,
        device="cuda",
        workers=0,
        pin_memory=False,
    )
    for epoch in range(3):
        loader.set_epoch(epoch)
        assert len(list(loader)) == 5
    assert fake_cuda.streams_created == 1
    loader.close()


def test_worker_init_registers_a_hard_exit_that_skips_native_teardown():
    code = textwrap.dedent(
        """
        import atexit
        from stable_pretraining.data.loader._batches import worker_init
        atexit.register(lambda: print("full interpreter teardown"))
        worker_init(0)
        print("worker done", flush=False)
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "worker done"


def _close_and_collect_exit_codes(loader):
    iterator = loader._data_loader._iterator
    procs = list(iterator._workers)
    loader.close()
    for p in procs:
        p.join(30)
    return [p.exitcode for p in procs]


def test_early_break_close_cycles_leave_no_aborted_workers(tmp_path):
    ds = _image_ds(tmp_path, n=40)
    tf = T.Compose(
        T.RandomResizedCrop(32, scale=(0.25, 0.75)), T.Flip(p=0.5), T.Normalize()
    )
    planner, source = _jpeg_planner_with(tmp_path, tf, n=40)
    codes = []
    for cycle in range(3):
        for loader in (
            PlanLoader.from_dataset(
                ds, 4, transforms=_fused_tf(), workers=2, shuffle=True, seed=cycle
            ),
            PlanLoader(planner, source, batch_size=4, seed=cycle, workers=2),
        ):
            for i, _batch in enumerate(loader):
                if i == 1:
                    break
            codes += _close_and_collect_exit_codes(loader)
    assert codes == [0] * (2 * 2 * 3)


def _bytes_loader(tmp_path, tf, **kw):
    planner, source = _jpeg_planner_with(tmp_path, tf)
    return (
        planner,
        source,
        PlanLoader(
            planner,
            source,
            batch_size=4,
            seed=55,
            device="cuda",
            workers=0,
            pin_memory=False,
            **kw,
        ),
    )


def _staged_batches(loader, count):
    spec = PlanBatches(
        loader.planner, loader.source, 4, 55, make_control(0, 0, count, shared=False), loader.key, False, False, 0,
        "torch", None, "bytes", None,
    )  # fmt: skip
    return list(spec)


MV = T.MultiView(
    {
        "global": T.Compose(
            T.RandomResizedCrop(32, scale=(0.4, 1.0)), T.Flip(p=0.5), T.Normalize()
        ),
        "local": T.Compose(T.RandomResizedCrop(16, scale=(0.1, 0.4)), T.Normalize()),
    }
)


def test_bytes_stage_ships_a_slim_plan_and_a_prepared_canvas(tmp_path, fake_cuda):  # noqa: F811
    planner, source, loader = _bytes_loader(tmp_path, MV)
    assert loader.codec_stage == "bytes"
    full_plan, buf, piece_start = fetch_batch_bytes(planner, source, 4, 55, 0)
    staged = _staged_batches(loader, 2)[0]
    assert staged.kind == "codec" and staged.canvas is not None
    assert (
        len(staged.plan) == 4
        and len(staged.plan.units.ids) == 0
        and len(staged.plan.piece_unit) == 0
    )
    assert staged.piece_start.numel() == 0
    assert all(
        isinstance(g.buf_off, torch.Tensor) and isinstance(g.out_off, torch.Tensor)
        for g in staged.canvas.groups
    )
    assert len(pickle.dumps(staged.plan)) < len(pickle.dumps(full_plan))
    np.testing.assert_array_equal(staged.buf.numpy(), buf)
    np.testing.assert_array_equal(staged.plan.base, full_plan.base)
    np.testing.assert_array_equal(staged.plan.record, full_plan.record)


@pytest.mark.parametrize("dct_scale", ["1/1", "auto"])
def test_decode_from_a_prepared_canvas_equals_decode_from_the_plan(tmp_path, dct_scale):
    from stable_datasets.codecs import RestartJpeg
    from stable_pretraining.data.loader import Planner

    tf = T.Compose(
        T.RandomResizedCrop(32, scale=(0.25, 0.75)), T.Flip(p=0.5), T.Normalize()
    )
    planner, source = _jpeg_planner_with(tmp_path, tf)
    planner = Planner(
        RestartJpeg(dct_scale=dct_scale), planner.records, tf, sampler=planner.sampler
    )
    sel = _select_site1_decode(planner, "cpu", False)
    plan, buf, piece_start = fetch_batch_bytes(planner, source, 4, 55, 0)
    prepared = prepare_decode(plan, planner, buf, piece_start, sel)
    assert prepared is not None
    prepared = prepared.to_tensors()
    plain = decode_plan_canvas(
        plan, planner, buf, piece_start, decode_fast=sel, device="cpu"
    )
    fast = decode_plan_canvas(
        plan.slim(),
        planner,
        buf,
        np.zeros(0, np.int64),
        decode_fast=sel,
        device="cpu",
        prepared=prepared,
    )
    for a, b in zip(plain[0].__dict__.values(), fast[0].__dict__.values()):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_sampling_ratios_equal_the_scalar_rule():
    rng = np.random.default_rng(0)
    shapes = rng.integers(8, 4000, (3000, 2))
    for size, scale, ratio in [
        (224, (0.08, 1.0), (3 / 4, 4 / 3)),
        (96, (0.05, 0.32), (3 / 4, 4 / 3)),
        (32, (0.25, 0.75), (0.5, 2.0)),
    ]:
        op = T.RandomResizedCrop(size, scale=scale, ratio=ratio)
        np.testing.assert_array_equal(
            op.sampling_ratios(shapes), [op.sampling_ratio(s) for s in shapes]
        )


# PackedViews
def test_packed_views_hand_back_every_array_as_a_typed_view_of_one_buffer():
    rng = np.random.default_rng(0)
    arrays = [
        {
            "sample_idx": np.arange(5),
            "ly0": rng.integers(0, 90, 5),
            "boxes": rng.random((5, 4)).astype(np.float32) * 100,
            "flip": rng.random(5) < 0.5,
            "jitter": rng.random((5, 4)).astype(np.float32),
        },
        {
            "sample_idx": np.arange(3),
            "patch_idx": rng.integers(0, 49, (3, 7)),
            "hue": np.zeros(3, np.float32),
        },
    ]
    metas = [{"B": 5}, {"B": 3}]
    packed = pack_launches(list(zip(metas, arrays)))
    assert (
        isinstance(packed, PackedViews)
        and packed.buf.dtype == torch.uint8
        and packed.buf.ndim == 1
    )
    for i, want in enumerate(arrays):
        launch = packed.launch(i)
        assert launch.meta == metas[i] and launch.fields.keys() == want.keys()
        for name, arr in want.items():
            got = launch.fields[name]
            assert tuple(got.shape) == arr.shape
            assert got.dtype == {
                "flip": torch.uint8,
                "boxes": torch.float32,
                "jitter": torch.float32,
            }.get(name, torch.float32 if name == "hue" else torch.int32)
            np.testing.assert_array_equal(
                got.numpy(), np.asarray(arr).astype(got.numpy().dtype)
            )
            assert (
                got.untyped_storage().data_ptr()
                == packed.buf.untyped_storage().data_ptr()
            )
    assert packed.to("cpu") is packed
    assert map_tensors(packed, lambda t: t.clone()).metas == packed.metas


# The launch path, packed vs inline, on CPU tensors with recording kernels
class _Recorder:
    def __init__(self, calls: list, name: str):
        self.calls, self.name = calls, name

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append(
                (
                    self.name,
                    tuple(grid),
                    [a.clone() if isinstance(a, torch.Tensor) else a for a in args],
                    kwargs,
                )
            )

        return launch


@pytest.fixture
def fake_triton(monkeypatch):
    calls: list = []
    counts = {"host_tensors": 0}
    for name in ("_canvas_view_kernel", "_canvas_jitter_kernel"):
        monkeypatch.setattr(kernels, name, _Recorder(calls, name), raising=False)
    monkeypatch.setattr(
        runners, "_can_use_triton_canvas", lambda src, channels_ok: channels_ok
    )
    monkeypatch.setattr(runners, "run_trailing_ops", lambda ops, params, x, **kw: x)
    monkeypatch.setattr(
        torch, "empty", torch.zeros
    )  # kernels are no-ops: keep the output buffers comparable
    for name in ("as_tensor", "tensor", "from_numpy"):
        orig = getattr(torch, name)

        def counted(*a, _orig=orig, **kw):
            counts["host_tensors"] += 1
            return _orig(*a, **kw)

        monkeypatch.setattr(torch, name, counted)
    return calls, counts


def _view(size, scale, *, blur=False, patch=None):
    ops = [
        T.RandomResizedCrop(size, scale=scale),
        T.Flip(p=0.5),
        T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
        T.Grayscale(p=0.2),
        T.Solarize(0.5, p=0.2),
    ]
    if blur:
        ops.append(T.GaussianBlur(5, p=0.5))
    ops.append(T.Normalize())
    if patch:
        ops.append(T.PatchMask(patch_size=patch, keep_ratio=0.5))
    return T.Compose(*ops)


CHAINS = {
    "single": lambda: _view(32, (0.25, 0.75)),
    "multiview": lambda: T.MultiView(
        {"g": _view(32, (0.4, 1.0), blur=True), "l": _view(16, (0.1, 0.4))}
    ),
    "sparse": lambda: _view(32, (0.3, 0.9), patch=8),
}


def _canvas_and_params(tmp_path, tf, dct_scale):
    from stable_datasets.codecs import RestartJpeg
    from stable_pretraining.data.loader import Planner

    planner, source = _jpeg_planner_with(tmp_path, tf)
    planner = Planner(
        RestartJpeg(dct_scale=dct_scale), planner.records, tf, sampler=planner.sampler
    )
    sel = _select_site1_decode(planner, "cpu", False)
    plan, buf, piece_start = fetch_batch_bytes(planner, source, 4, 55, 0)
    canvas, _, params, _, _ = decode_plan_canvas(
        plan, planner, buf, piece_start, decode_fast=sel, device="cpu"
    )
    canvas = dataclasses.replace(canvas, canvas=torch.from_numpy(canvas.canvas))
    prepared = prepare_decode(plan, planner, buf, piece_start, sel)
    view_plan = _select_site2_view(tf, "cpu", False, modality="img2d")[2]
    return planner, plan, canvas, params, prepared, view_plan


def _run(canvas, view_plan, params, plan, **kw):
    return execute.execute_view_fast_canvas(
        canvas, view_plan, params, base_boxes=plan.base, device="cpu", **kw
    )


def _assert_same_launches(a: list, b: list):
    assert [(n, g) for n, g, _, _ in a] == [(n, g) for n, g, _, _ in b]
    for (_, _, args_a, kw_a), (_, _, args_b, kw_b) in zip(a, b):
        assert kw_a == kw_b and len(args_a) == len(args_b)
        for x, y in zip(args_a, args_b):
            if isinstance(x, torch.Tensor):
                assert x.dtype == y.dtype and x.shape == y.shape
                assert torch.equal(
                    x.view(torch.uint8) if x.dtype != torch.uint8 else x,
                    y.view(torch.uint8) if y.dtype != torch.uint8 else y,
                )
            else:
                assert x == y


@pytest.mark.parametrize(
    "chain, dct_scale", [("single", "1/1"), ("multiview", "auto"), ("sparse", "1/1")]
)
def test_packed_launches_equal_the_per_branch_inline_launches(
    tmp_path, fake_triton, monkeypatch, chain, dct_scale
):
    calls, _ = fake_triton
    tf = CHAINS[chain]()
    planner, plan, canvas, params, prepared, view_plan = _canvas_and_params(
        tmp_path, tf, dct_scale
    )

    _run(
        canvas, view_plan, params, plan
    )  # CPU canvas: every branch extracts and copies its own arrays
    per_branch, calls[:] = list(calls), []

    monkeypatch.setattr(execute, "_on_cuda", lambda pixels: True)
    _run(
        canvas, view_plan, params, plan
    )  # main-process batch pack: one buffer for all branches
    inline_batch, calls[:] = list(calls), []

    launches = prepare_site2(
        plan, planner, prepared, view_plan
    )  # what a worker builds from the prepared canvas
    assert isinstance(launches, PackedViews) and launches.buf.device.type == "cpu"
    _run(canvas, view_plan, params, plan, launches=launches)
    worker_packed = list(calls)

    assert per_branch, "the Triton launch path did not run"
    _assert_same_launches(per_branch, inline_batch)
    _assert_same_launches(per_branch, worker_packed)


def test_worker_packed_launches_make_no_host_tensor_in_the_main_process(
    tmp_path, fake_triton, monkeypatch
):
    calls, counts = fake_triton
    tf = CHAINS["multiview"]()
    planner, plan, canvas, params, prepared, view_plan = _canvas_and_params(
        tmp_path, tf, "1/1"
    )
    launches = prepare_site2(plan, planner, prepared, view_plan)

    def host_tensors(**kw):
        counts["host_tensors"] = 0
        _run(canvas, view_plan, params, plan, **kw)
        return counts["host_tensors"]

    n_branches = len(view_plan.branches)
    per_branch = (
        host_tensors()
    )  # a CPU canvas packs and copies each branch on its own: one buffer per branch
    monkeypatch.setattr(execute, "_on_cuda", lambda pixels: True)
    batch_inline = (
        host_tensors()
    )  # a CUDA canvas without worker packing: one buffer for the whole batch
    assert (per_branch, batch_inline) == (n_branches, 1)
    assert (
        host_tensors(launches=launches) == 0
    )  # packed by a worker: the main process only copies the buffer


def test_view_launches_are_none_when_a_branch_cannot_be_packed(tmp_path):
    tf = CHAINS["multiview"]()
    planner, plan, canvas, params, prepared, view_plan = _canvas_and_params(
        tmp_path, tf, "1/1"
    )
    assert (
        prepare_view_launches(canvas, view_plan, params, base_boxes=plan.base)
        is not None
    )
    gray = dataclasses.replace(canvas, channels=np.array([3, 1, 3, 3]))
    assert prepare_view_launches(gray, view_plan, params, base_boxes=plan.base) is None
    assert prepare_site2(plan, planner, None, view_plan) is None
    assert prepare_site2(plan, planner, prepared, None) is None


def test_bytes_stage_ships_packed_views_and_the_main_stage_accepts_them(
    tmp_path, fake_cuda
):  # noqa: F811
    tf = CHAINS["multiview"]()
    planner, source = _jpeg_planner_with(tmp_path, tf)
    loader = PlanLoader(
        planner,
        source,
        batch_size=4,
        seed=55,
        device="cuda",
        workers=0,
        pin_memory=False,
    )
    assert loader.codec_stage == "bytes"
    spec = PlanBatches(
        planner, source, 4, 55, make_control(0, 0, 2, shared=False), loader.key, False, False, 0,
        "torch", None, "bytes", None, loader.fused_views,
    )  # fmt: skip
    staged = list(spec)[0]
    assert isinstance(staged.views, PackedViews) and len(staged.views.metas) == 2
    assert (
        staged.views.buf.device.type == "cpu" and staged.views.buf.dtype == torch.uint8
    )
    ref = list(PlanLoader(planner, source, batch_size=4, seed=55))
    got = list(loader)
    loader.close()
    assert len(got) == len(ref)
    for a, b in zip(got, ref):
        assert torch.equal(a["g"]["sample_idx"], b["g"]["sample_idx"])

    reference_spec = PlanBatches(
        planner, source, 4, 55, make_control(0, 0, 1, shared=False), "image", True, False, 0,
        "torch", None, "bytes", None, False,
    )  # fmt: skip
    assert list(reference_spec)[0].views is None


# PlanLoader(batches=N) with N past the epoch stops at the epoch end
@pytest.mark.parametrize("workers", [0, 2])
def test_planner_loader_caps_batches_at_the_epoch_end(tmp_path, workers):
    planner, source = _jpeg_planner_with(
        tmp_path, CHAINS["single"](), n=18
    )  # 5 batches of 4 (the last has 2)
    loader = PlanLoader(
        planner, source, batch_size=4, seed=55, batches=12, workers=workers
    )
    got = list(loader)
    loader.close()
    assert len(loader) == len(got) == 5
    assert [len(b["sample_idx"]) for b in got] == [4, 4, 4, 4, 2]
    assert sorted(torch.cat([b["sample_idx"] for b in got]).tolist()) == list(range(18))
    if workers:
        return
    assert (
        len(
            list(
                PlanLoader(planner, source, batch_size=4, seed=55, start=3, batches=10)
            )
        )
        == 2
    )
    assert len(list(PlanLoader(planner, source, batch_size=4, seed=55, batches=3))) == 3
    assert (
        len(
            list(PlanLoader(planner, source, batch_size=4, seed=55, start=9, batches=3))
        )
        == 0
    )
    got = list(
        PlanLoader(planner, source, batch_size=4, seed=55, batches=12, drop_last=True)
    )
    assert [len(b["sample_idx"]) for b in got] == [4, 4, 4, 4]


def test_dataset_loader_caps_batches_at_the_epoch_end_and_endless_samplers_yield_exactly_the_batches(
    tmp_path,
):
    ds = _image_ds(tmp_path, n=16)
    loader = PlanLoader.from_dataset(ds, 4, batches=9, workers=2)
    got = list(loader)
    loader.close()
    assert len(loader) == len(got) == 4
    assert all(len(b["id"]) == 4 for b in got)
    assert sorted(torch.cat([b["id"] for b in got]).tolist()) == list(range(16))
    loader = PlanLoader.from_dataset(ds, 4, sampler="uniform", batches=11, seed=1)
    got = list(loader)
    loader.close()
    assert len(got) == 11 and all(len(b["id"]) == 4 for b in got)


def _site2_img2d_cases():
    from stable_pretraining.tests.unit.kernels.test_site2_views import SITE2_CASES

    return [c for c in SITE2_CASES if c[1] == "img2d"]


def test_every_img2d_site2_entry_reaches_the_cuda_launch_with_packed_arrays(
    fake_triton,
):
    """The GPU-only equivalence test fails with a ``TypeError`` if any entry calls the launch with a stale signature;
    this runs the same entries on CPU tensors with recording kernels so CPU CI catches that.
    """
    from stable_pretraining.data.pipeline import compile_pipeline

    calls, _ = fake_triton
    for _, _, signature, tf in _site2_img2d_cases():
        calls.clear()
        gen = torch.Generator().manual_seed(1)
        batch = {
            "image": torch.randint(
                0, 256, (4, 3, 96, 112), dtype=torch.uint8, generator=gen
            )
        }
        shapes = {"image": np.tile([96, 112], (4, 1))}
        paired = signature == ("img2d.paired_spatial",)
        if paired:
            batch["mask"] = torch.randint(
                0, 21, (4, 96, 112), generator=gen, dtype=torch.int64
            )
            shapes["mask"] = np.tile([96, 112], (4, 1))
        compiled = compile_pipeline(
            tf, input_keys=list(batch), warn_fusion_breaks=False
        )
        params = compiled.draw(np.random.default_rng(42), shapes)

        out = compiled.apply_batch(batch, params, reference=False)
        assert (
            len([c for c in calls if c[0] == "_canvas_view_kernel"]) == 1
            and out["image"].shape[0] == 4
        ), signature
        if paired:
            assert (
                out["mask"].dtype == batch["mask"].dtype and out["mask"].shape[0] == 4
            )


def test_shm_ring_pack_unpack_alias_overflow_and_release():
    from stable_pretraining.data.loader.stages import (
        PackedStaged,
        RingStaged,
        ShmRing,
        pack_into_ring,
        unpack_staged,
    )

    ring = ShmRing(workers=2, slots=3, slot_bytes=4096)
    try:
        idx0, slot0 = ring.acquire(0, 0)
        assert idx0 == 0 and slot0 is not None
        view = slot0[:128]
        view.copy_(torch.arange(128, dtype=torch.uint8))
        extra = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
        staged = StagedBatch(
            kind="ready", batch={"raw": view, "idx": extra}, buf=view
        )
        packed = pack_into_ring(staged, ring, 0, idx0, slot0)
        assert isinstance(packed, RingStaged)
        assert int(ring.busy[0, 0].item()) == 1
        assert packed.staged.buf.offset == 0 and packed.staged.batch["raw"].offset == 0
        assert packed.used < 256
        unpacked = unpack_staged(packed)
        assert torch.equal(unpacked.buf, torch.arange(128, dtype=torch.uint8))
        assert torch.equal(unpacked.batch["idx"], extra)
        packed.release()
        assert int(ring.busy[0, 0].item()) == 0

        for seq in range(5):
            slot_idx, slot = ring.acquire(1, seq)
            assert slot is not None
            rs = pack_into_ring(
                StagedBatch(kind="ready", batch={"x": torch.ones(16)}),
                ring,
                1,
                slot_idx,
                slot,
            )
            assert isinstance(rs, RingStaged)
            rs.release()
        assert (ring.busy[1] == 0).all()

        idx_ov, slot_ov = ring.acquire(0, 1)
        assert idx_ov == 1 and slot_ov is not None
        huge = torch.zeros(8192, dtype=torch.uint8)
        ov = pack_into_ring(
            StagedBatch(kind="ready", batch={"big": huge}), ring, 0, idx_ov, slot_ov
        )
        assert isinstance(ov, PackedStaged)
        assert int(ring.busy[0, 1].item()) == 0
        assert unpack_staged(ov).batch["big"].numel() == 8192
    finally:
        ring.close()


def test_prepare_decode_finds_cuda_prepare_hooks_without_cuda():
    from types import SimpleNamespace

    from stable_datasets.codecs import JpegFrames
    from stable_datasets.codecs.registry import (
        codec_signature,
        ensure_decode_paths,
        lookup_decode,
    )
    from stable_datasets.codecs.video_decode import _prepare_jpeg_frames
    from stable_pretraining.data.loader.plan import prepare_decode

    codec = JpegFrames()
    planner = SimpleNamespace(
        codec=codec,
        signature=codec_signature(codec),
        records=SimpleNamespace(shapes=np.zeros((1, 2), np.int64)),
    )
    ensure_decode_paths()
    entry = lookup_decode(planner.codec.name, planner.signature, "cuda")
    assert entry is not None and entry.prepare is _prepare_jpeg_frames
    assert callable(prepare_decode)


def test_gather_kept_out_buffer_matches_fresh_including_nan_and_inf():
    from stable_pretraining.data.pipeline.kernels.timeseries import gather_kept

    rng = np.random.default_rng(7)
    x = torch.from_numpy(rng.standard_normal((4, 128, 6)).astype(np.float32))
    x[0, 3, 1] = float("nan")
    x[1, 10, 2] = float("inf")
    x[2, 20, 3] = float("-inf")
    ops = [
        T.NanFill(0.0),
        T.InstanceNorm1D(),
        T.PatchMask1D(patch_size=16, keep_ratio=0.5),
    ]
    keep = np.array([[0, 2, 5, 7], [1, 3, 4, 6], [0, 1, 2, 3], [4, 5, 6, 7]], np.int64)
    params = [{}, {}, {"patch_idx": keep}]
    want, params_w = gather_kept(x, ops, params)
    out = torch.empty_like(want)
    got, params_g = gather_kept(x, ops, params, out=out)
    assert got is out
    torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(
        params_g[-1]["mean"], params_w[-1]["mean"], rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        params_g[-1]["rstd"], params_w[-1]["rstd"], rtol=1e-6, atol=1e-6
    )
