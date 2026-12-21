"""Dual CPU + GPU decoding (``cpu_decode_fraction=``): CPU workers decode some batches while the CUDA stream decodes the rest.

``fake_cuda`` (see ``test_cuda_stages``) runs the CUDA entries on CPU tensors, so the routing, staging, resume and
reporting are checked on any machine; H.264 has no CPU simulation of its Triton decoder, so those tests swap in the CPU
decoder behind the CUDA entry (counting its calls). The tests at the bottom need a real GPU.
"""

from __future__ import annotations

import dataclasses
import shutil
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import stable_pretraining.data.pipeline as T
from stable_pretraining.data.loader import EpochSampler, PlanLoader, Uniform, engine
from stable_pretraining.data.loader import _batches as batches_mod
from stable_pretraining.data.loader._batches import (
    PlanBatches,
    make_control,
    read_share,
    set_share,
    write_control,
)
from stable_pretraining.data.loader.decode_split import (
    DecodeCounts,
    DecodeSplit,
    OffloadPacer,
    check_cpu_decode_fraction,
)
from stable_pretraining.data.loader.scaling import estimate_shm
from stable_pretraining.data.loader.stages import (
    _record_stream,
    check_worker_stage_cpu,
    unpack_staged,
)
from stable_pretraining.tests.unit.loader.test_cuda_stages import (  # noqa: F401
    _invert,
    _jpeg_planner_with,
    _stop,
    _wait_no_children,
    fake_cuda,
    needs_cuda,
)


use_fake_cuda = pytest.mark.usefixtures("fake_cuda")

N_IMAGES = 40
BATCH = 4
BATCHES = N_IMAGES // BATCH


def _tf():
    return T.Compose(
        T.RandomResizedCrop(32, scale=(0.25, 0.75)), T.Flip(p=0.5), T.Normalize()
    )


def _jpeg(tmp_path, tf=None):
    return _jpeg_planner_with(tmp_path, tf or _tf(), n=N_IMAGES)


def _loader(planner, source, **kw):
    kw = {"batch_size": BATCH, "seed": 55, "device": "cuda", "pin_memory": False, **kw}
    return PlanLoader(planner, source, **kw)


def _same(got, ref, atol=1e-5, *, numbered=True):
    assert len(got) == len(ref) > 1
    for a, b in zip(got, ref):
        assert torch.equal(a["sample_idx"], b["sample_idx"]) and (
            not numbered or a["batch"] == b["batch"]
        )
        assert a["image"].shape == b["image"].shape
        assert torch.allclose(a["image"].float(), b["image"].float(), atol=atol)


def _routes(loader, epoch=0, cursor_batches=0):
    """Which batches (``"cpu"`` / ``"gpu"``) the loader's fixed split routes to the CPU workers, by step."""
    split = loader.decode_split
    return [
        "cpu" if split.fixed(b, epoch, 0) else "gpu"
        for b in range(cursor_batches, BATCHES)
    ]


def _staged(loader, n):
    dl = loader._build_data_loader()
    write_control(loader._ctrl, 0, 0, n)
    staged = [unpack_staged(s) for s in dl]
    _stop(dl)
    return staged


def test_record_stream_rebuilds_a_cuda_stream_before_the_tensor_sees_it():
    """``Tensor.record_stream`` accepts a ``torch.Stream`` and rejects anything else.

    A stand-in that carries ``stream_id``, ``device_index`` and ``device_type`` is rebuilt into a
    ``torch.Stream`` before a real tensor sees it. A stream double with none of those ids stays as it
    is for a tensor-like double, and is not passed through to a real tensor.
    """

    class _CudaStream:
        stream_id = 7
        device_index = 0
        device_type = 1

    class _OnCuda(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    frame = torch.empty(0).as_subclass(_OnCuda)
    with pytest.raises(RuntimeError, match="unknown parameter type"):
        frame.record_stream(_CudaStream())
    # Past the binding check the CPU storage has no record_stream kernel.
    with pytest.raises(NotImplementedError, match="record_stream"):
        _record_stream({"frame": [frame]}, _CudaStream())

    seen = []

    class _CudaTensor:
        is_cuda = True

        def record_stream(self, stream):
            if type(stream) is not torch.Stream:
                raise RuntimeError("unknown parameter type")
            seen.append(stream)

    _record_stream(_CudaTensor(), _CudaStream())
    assert (seen[0].stream_id, seen[0].device_index, seen[0].device_type) == (7, 0, 1)

    class _Plain:
        name = "default"

    class _Fake:
        is_cuda = True

        def __init__(self):
            self.got = None

        def record_stream(self, stream):
            self.got = stream

    fake, plain = _Fake(), _Plain()
    _record_stream(fake, plain)
    assert fake.got is plain
    # The fixture's stand-in stream must not reach a real tensor's binding.
    _record_stream(frame, plain)
    same = torch.Stream(stream_id=3, device_index=1, device_type=1)
    _record_stream(_CudaTensor(), same)
    assert seen[-1] is same


# -- the split itself ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("value", [True, False, "gpu", "AUTO", -0.1, 1.5, None, [0.5]])
def test_cpu_decode_fraction_rejects_anything_but_a_share_or_auto(value):
    with pytest.raises(ValueError, match="cpu_decode_fraction must be a share in"):
        check_cpu_decode_fraction(value)


@pytest.mark.parametrize(
    "value, want",
    [(0, 0.0), (1, 1.0), (0.25, 0.25), (np.float32(0.5), 0.5), ("auto", "auto")],
)
def test_cpu_decode_fraction_accepts_shares_and_auto(value, want):
    assert check_cpu_decode_fraction(value) == want


@pytest.mark.parametrize("share", [0.1, 0.25, 0.5, 2 / 3, 0.9])
def test_fixed_share_spreads_evenly_and_ignores_workers_and_resume_point(share):
    split = DecodeSplit(share, batch_size=4, seed=7)
    for epoch in (0, 1, 5):
        pattern = [split.fixed(b, epoch, 0) for b in range(60)]
        for start in range(
            0, 40
        ):  # every window of 20 batches holds share * 20, to within a batch or two
            assert abs(sum(pattern[start : start + 20]) - 20 * share) <= 2
        # a resumed window (cursor in samples) sees the same step, so the same route
        assert [split.fixed(b, epoch, 4 * 13) for b in range(10)] == pattern[13:23]
    assert [split.fixed(b, 0, 0) for b in range(60)] != [
        split.fixed(b, 1, 0) for b in range(60)
    ]


def test_fixed_share_steps_are_the_same_on_every_rank():
    two = DecodeSplit(0.5, batch_size=4, world_size=2, seed=3)
    assert (
        two.step(5, 0) == 5 and two.step(0, 4 * 2 * 7) == 7
    )  # cursor counts every rank's samples
    assert [two.fixed(b, 0, 0) for b in range(3, 8)] == [
        two.fixed(b, 0, 4 * 2 * 3) for b in range(5)
    ]
    assert not DecodeSplit(0.0, 4).fixed(3, 0, 0) and DecodeSplit(1.0, 4).fixed(3, 0, 0)


@pytest.mark.parametrize("workers", [2, 3, 4, 8])
@pytest.mark.parametrize("share", [0.25, 0.5, 0.75])
def test_cpu_batches_spread_over_every_worker_instead_of_landing_on_one(workers, share):
    """Batches are dealt to workers round-robin. A periodic pattern ("every fourth batch" for 0.25 with 4 workers) puts
    every CPU batch on one worker, whose slow decodes then stall the ordered stream; the split must spread them.
    """
    split = DecodeSplit(share, batch_size=4, seed=3)
    steps = 64 * workers
    cpu = [split.cpu(b, epoch=0, cursor=0) for b in range(steps)]
    per_worker = [sum(cpu[w::workers]) for w in range(workers)]
    assert abs(sum(cpu) - share * steps) <= 3
    assert all(abs(n - share * 64) <= 4 for n in per_worker)


def test_adaptive_split_follows_the_share_it_is_given_and_describes_itself():
    split = DecodeSplit(None, 4)
    assert split.adaptive
    assert not any(
        split.cpu(b, epoch=0, cursor=0) for b in range(20)
    )  # no share yet: GPU decode
    assert all(split.cpu(b, epoch=0, cursor=0, share=1.0) for b in range(20))
    half = sum(split.cpu(b, epoch=0, cursor=0, share=0.5) for b in range(200))
    assert abs(half - 100) <= 3
    assert (
        "not reproducible" in split.describe()
        and "cpu_decode_fraction=0.25" in DecodeSplit(0.25, 4).describe()
    )


def test_control_carries_the_window_and_the_share_to_the_workers():
    ctrl = make_control(0, 0, None, shared=False)
    assert read_share(ctrl) == 0.0
    set_share(ctrl, 0.35)
    assert read_share(ctrl) == 0.35
    write_control(ctrl, 1, 2, 8, 12, 0.5)
    assert ctrl[:4].tolist() == [1, 2, 8, 12] and read_share(ctrl) == 0.5
    write_control(ctrl, 1, 0, None)
    assert read_share(ctrl) == 0.0


def test_pacer_stays_on_the_gpu_for_a_consumer_with_no_step():
    pacer = OffloadPacer()
    for _ in range(50):  # a loader benchmark: no step between batches, never starved
        pacer.update(wait=0.01, user=0.0, interval=1.0)
    assert pacer.share == 0.0


def test_pacer_climbs_while_the_step_dominates_and_the_workers_keep_up():
    pacer = OffloadPacer()
    shares = [pacer.update(wait=0.0, user=0.8, interval=1.0) for _ in range(12)]
    assert shares[0] == pytest.approx(0.1) and shares[-1] == 1.0
    assert shares == sorted(shares)


def test_pacer_halves_the_share_when_the_consumer_waits_on_the_workers():
    pacer = OffloadPacer()
    for _ in range(6):
        pacer.update(wait=0.0, user=0.8, interval=1.0)
    top = pacer.share
    assert pacer.update(wait=0.3, user=0.5, interval=1.0) == pytest.approx(top / 2)
    for _ in range(10):
        pacer.update(wait=0.5, user=0.1, interval=1.0)
    assert pacer.share == 0.0  # storage-bound or CPU-bound: back on the GPU decoder
    assert (
        pacer.update(wait=0.05, user=0.3, interval=1.0) == 0.0
    )  # neither starved nor step-bound: hold


def test_pacer_measures_wait_and_step_time_from_the_iteration():
    pacer = OffloadPacer(window=2, up=0.5)

    def source():
        for i in range(8):
            time.sleep(0.002)
            yield i

    pacer.begin()
    for _ in pacer.timed(source()):
        pacer.handed()
        time.sleep(0.03)  # the consumer's step
        pacer.returned()
    assert (
        pacer.share > 0.0
    )  # the step dominated every window and the 2 ms waits never starved it


@pytest.mark.parametrize("U", [0.0, 5.0])
def test_a_pacer_beats_the_queue_depth_rule_on_an_ordered_worker_pipeline(U):
    """The diagnosed failure of the first "auto": it sent a batch to the CPU whenever finished batches waited for the
    consumer. With a fast consumer the main thread's own GPU-decode time is the bottleneck, so the queue is always
    full, 70+% of batches went to the CPU decoders (several times slower per batch), and batches finished behind a
    slow CPU batch also count as waiting, which kept the queue full: slower than both fixed extremes.
    """
    gpu_only = _simulate(U, lambda b, st: False)
    cpu_only = _simulate(U, lambda b, st: True)
    old = _simulate(U, lambda b, st: st.queued >= 5)
    pacer = OffloadPacer()
    new = _simulate(
        U,
        lambda b, st: (
            pacer.share > 0 and DecodeSplit(None, 1).point(b, 0, 0) < pacer.share
        ),
        pacer,
    )
    best = min(gpu_only[0], cpu_only[0])
    if U == 0.0:
        assert (
            old[1] > 0.5 and old[0] > 2 * gpu_only[0]
        )  # the old rule: mostly CPU, and much slower than GPU-only
        assert new[1] == 0.0 and new[0] <= 1.05 * gpu_only[0]
    else:
        assert (
            new[0] <= 1.1 * best
        )  # a slow step: the pacer finds the CPU route and keeps the workers fed
        assert new[1] > 0.5


def test_a_periodic_split_lands_on_one_worker_and_stalls_the_stream():
    every_fourth = _simulate(0.0, lambda b, st: b % 4 == 0, cpu_cost=6.0)
    spread = _simulate(
        0.0, lambda b, st: DecodeSplit(0.25, 1).cpu(b, epoch=0, cursor=0), cpu_cost=6.0
    )
    assert spread[0] < 0.8 * every_fourth[0]


def test_each_workers_cold_first_cpu_batch_is_what_slows_a_spread_share_on_h264():
    """The diagnosed regression of spreading a fixed share: a spawned worker's first CPU decode costs ~0.6 s (numba and
    scipy start up in it). One worker taking every CPU batch pays it once, in the benchmark's warm-up; spread over four
    workers, two or three pay it inside the timed window, and the ordered stream waits for each. The numbers are the
    H100 run's, in ms: GPU-only 5 per batch, a CPU batch 85, a cold one 600 more, 8 warm-up and 50 timed batches.
    """
    h264 = {
        "n": 58,
        "warmup": 8,
        "cpu_cost": 85.0,
        "byte_cost": 3.0,
        "gpu_finish": 5.0,
        "cpu_finish": 1.0,
    }
    spread = DecodeSplit(0.25, 16, seed=1)
    spread_route = lambda b, st: spread.cpu(b, epoch=0, cursor=0)  # noqa: E731
    clustered = lambda b, st: b % 4 == 0  # noqa: E731
    for U, measured_cold, measured_warm in [(0.0, 34.5, 11.0), (30.0, 49.8, 34.0)]:
        cold = _simulate(U, spread_route, cold=600.0, **h264)[0]
        warm = _simulate(U, spread_route, cold=0.0, **h264)[0]
        assert cold == pytest.approx(measured_cold, rel=0.1) and warm == pytest.approx(
            measured_warm, rel=0.1
        )
    assert _simulate(0.0, clustered, cold=600.0, **h264)[0] == pytest.approx(
        22.3, rel=0.1
    )  # the old clustered split
    # no cold start (workers warmed at start-up): a slow step finds the spread share no worse than GPU-only, and the
    # CPU-only extreme the best
    gpu_only = _simulate(30.0, lambda b, st: False, **h264)[0]
    cpu_only = _simulate(30.0, lambda b, st: True, **h264)[0]
    assert _simulate(30.0, spread_route, **h264)[0] <= gpu_only < 36 and cpu_only < 32


class _State:
    queued = 0


def _simulate(
    U,
    route,
    pacer=None,
    *,
    n=400,
    workers=4,
    prefetch=2,
    cpu_cost=15.0,
    cpu_finish=0.1,
    byte_cost=0.1,
    gpu_finish=1.0,
    cold=0.0,
    warmup=0,
):
    """Discrete-time model of the ordered DataLoader: worker ``b % workers`` makes batch ``b`` (a CPU decode costs
    ``cpu_cost``, a byte batch ``byte_cost``; a worker's first CPU decode costs ``cold`` more), may only start it once
    batch ``b - workers * prefetch`` was consumed, and the main process takes batches in order: ``gpu_finish`` time
    units to finish a GPU-decoded one (``cpu_finish`` for a CPU-decoded one), then ``U`` for the training step. Returns
    ``(time per batch after the first warmup batches, share routed to the CPU)``.
    """
    finish: list[float | None] = [None] * n
    taken: list[float | None] = [None] * n
    free = [0.0] * workers
    cpu = [False] * n
    cooled = [False] * workers
    state = _State()

    def start(b, now):
        w = b % workers
        begin = max(free[w], now)
        state.queued = sum(1 for f in finish[:b] if f is not None and f <= begin) - sum(
            1 for t in taken[:b] if t is not None and t <= begin
        )
        cpu[b] = bool(route(b, state))
        extra = 0.0 if cooled[w] or not cpu[b] else cold
        cooled[w] = cooled[w] or cpu[b]
        finish[b] = begin + (cpu_cost + extra if cpu[b] else byte_cost)
        free[w] = finish[b]

    for b in range(min(n, workers * prefetch)):
        start(b, 0.0)
    now = last = wait_sum = user_sum = began = 0.0
    for b in range(n):
        wait = max(0.0, finish[b] - now)
        now += wait + (cpu_finish if cpu[b] else gpu_finish)
        taken[b] = now
        wait_sum, user_sum = wait_sum + wait, user_sum + U
        now += U
        if b + workers * prefetch < n:
            start(b + workers * prefetch, taken[b])
        if pacer is not None and (b + 1) % pacer.window == 0:
            pacer.update(wait_sum, user_sum, now - last)
            wait_sum = user_sum = 0.0
            last = now
        if b + 1 == warmup:
            began = now
    return (now - began) / (n - warmup), sum(cpu) / n


def test_decode_counts_report_both_shares():
    counts = DecodeCounts(cpu=1, gpu=3)
    assert counts.total == 4 and counts.cpu_share == 0.25 and counts.gpu_share == 0.75
    assert "cpu 1 batch(es) (25.0%)" in str(counts) and DecodeCounts().cpu_share == 0.0


# -- JPEG store ------------------------------------------------------------------------------------------------------


@use_fake_cuda
@pytest.mark.parametrize("workers", [0, 2])
def test_a_fixed_share_routes_those_batches_to_the_cpu_and_matches_pure_gpu_decode(
    tmp_path, workers
):
    planner, source = _jpeg(tmp_path)
    ref = list(_loader(planner, source, workers=0))
    loader = _loader(planner, source, workers=workers, cpu_decode_fraction=0.5)
    assert loader.codec_stage == "bytes" and loader.decode_split.share == 0.5
    got = list(loader)
    loader.close()
    _same(got, ref)
    want = _routes(loader)
    assert loader.decode_stats() == DecodeCounts(
        cpu=want.count("cpu"), gpu=want.count("gpu")
    )
    assert abs(want.count("cpu") - BATCHES // 2) <= 1 and want.count("gpu") >= 1


@use_fake_cuda
@pytest.mark.parametrize("workers", [0, 2])
def test_workers_hand_over_compressed_bytes_or_decoded_canvases_per_the_split(
    tmp_path, workers
):
    planner, source = _jpeg(tmp_path)
    loader = _loader(planner, source, workers=workers, cpu_decode_fraction=0.4)
    staged = _staged(loader, BATCHES)
    loader.close()
    kinds = ["hybrid" if r == "cpu" else "codec" for r in _routes(loader)]
    assert [s.kind for s in staged] == kinds and {"hybrid", "codec"} == set(kinds)
    for s in staged:
        check_worker_stage_cpu(s, stage="test")  # workers never hold a CUDA tensor
        if s.kind == "hybrid":
            assert s.src["canvas"].dtype == torch.uint8 and not s.src["canvas"].is_cuda
        else:
            assert s.buf.dtype == torch.uint8 and not s.buf.is_cuda


@use_fake_cuda
@pytest.mark.parametrize("workers", [0, 2])
def test_cpu_decode_fraction_one_decodes_every_batch_in_the_workers(tmp_path, workers):
    planner, source = _jpeg(tmp_path)
    ref = list(_loader(planner, source, workers=0))
    loader = _loader(planner, source, workers=workers, cpu_decode_fraction=1.0)
    assert loader.codec_stage == "hybrid" and loader.exec_device == "cpu"
    got = list(loader)
    loader.close()
    _same(got, ref)
    assert loader.decode_stats() == DecodeCounts(cpu=BATCHES, gpu=0)


@use_fake_cuda
def test_the_default_is_pure_gpu_decode_and_reports_no_split(tmp_path):
    planner, source = _jpeg(tmp_path)
    loader = _loader(planner, source, workers=0)
    assert (
        loader.decode_split is None
        and loader.cpu_decode_fraction == 0.0
        and loader._worker_stage() == "bytes"
    )
    list(loader)
    assert loader.decode_stats() == DecodeCounts(cpu=0, gpu=BATCHES)
    assert "decode split" not in str(loader.explain())


@use_fake_cuda
@pytest.mark.parametrize("workers_a, workers_b", [(2, 0), (0, 2), (2, 3)])
def test_resume_is_exact_across_worker_counts_with_a_fixed_share(
    tmp_path, workers_a, workers_b
):
    planner, source = _jpeg(tmp_path)
    full = _loader(planner, source, workers=0, cpu_decode_fraction=0.5)
    ref = list(full)
    first = _loader(planner, source, workers=workers_a, cpu_decode_fraction=0.5)
    it = iter(first)
    head = [next(it) for _ in range(3)]
    state = first.state_dict()
    first.close()
    assert state["samples_consumed"] == 3 * BATCH

    resumed = _loader(planner, source, workers=workers_b, cpu_decode_fraction=0.5)
    resumed.load_state_dict(state)
    tail = list(resumed)
    resumed.close()
    _same(
        head + tail, ref, numbered=False
    )  # a resumed run counts its batches from the resume point
    want = _routes(
        resumed, cursor_batches=3
    )  # the resumed run keeps each remaining batch on its original device
    assert resumed.decode_stats() == DecodeCounts(
        cpu=want.count("cpu"), gpu=want.count("gpu")
    )


@use_fake_cuda
def test_epochs_split_differently_but_deterministically_and_persistent_workers_keep_up(
    tmp_path,
):
    planner, source = _jpeg(tmp_path)
    loader = _loader(
        planner, source, workers=2, cpu_decode_fraction=0.5, persistent_workers=True
    )
    other = _loader(planner, source, workers=0, cpu_decode_fraction=0.5)
    try:
        for epoch in (0, 1, 0):
            loader.set_epoch(epoch)
            other.set_epoch(epoch)
            _same(list(loader), list(other))
        assert (
            loader.decode_stats() == other.decode_stats()
            and loader.decode_stats().total == 3 * BATCHES
        )
    finally:
        loader.close()
    assert _wait_no_children() == []


@use_fake_cuda
def test_a_cpu_only_op_in_the_chain_means_the_workers_already_decode_everything(
    tmp_path,
):
    tf = T.Compose(
        _invert,
        T.RandomResizedCrop(32, scale=(0.25, 0.75)),
        T.Flip(p=0.5),
        T.Normalize(),
    )
    planner, source = _jpeg(tmp_path, tf)
    with pytest.raises(ValueError, match="already decode every batch"):
        _loader(
            planner,
            source,
            workers=2,
            cpu_decode_fraction=0.5,
            warn_fusion_breaks=False,
        )
    loader = _loader(
        planner, source, workers=2, cpu_decode_fraction=1.0, warn_fusion_breaks=False
    )
    assert loader.codec_stage == "hybrid" and loader.decode_split.share == 1.0
    loader.close()


@use_fake_cuda
def test_a_pipeline_with_no_gpu_view_stage_says_which_stage_is_missing(tmp_path):
    planner, source = _jpeg(tmp_path, T.Compose(_invert))
    with pytest.raises(
        ValueError, match="no fused CUDA view stage.*every op is CPU-only"
    ):
        _loader(
            planner,
            source,
            workers=2,
            cpu_decode_fraction=0.5,
            warn_fusion_breaks=False,
        )
    with pytest.raises(
        ValueError,
        match="cpu_decode_fraction=1.0: .*no fused CUDA view stage matches this pipeline",
    ):
        _loader(
            planner,
            source,
            workers=2,
            cpu_decode_fraction=1.0,
            warn_fusion_breaks=False,
        )


@use_fake_cuda
def test_cpu_decode_fraction_validation_names_what_to_change(tmp_path):
    planner, source = _jpeg(tmp_path)
    with pytest.raises(ValueError, match="device='cuda'"):
        PlanLoader(planner, source, batch_size=BATCH, cpu_decode_fraction=0.5)
    with pytest.raises(ValueError, match="needs workers > 0"):
        _loader(planner, source, workers=0, cpu_decode_fraction="auto")
    with pytest.raises(ValueError, match="optimize='off'"):
        _loader(planner, source, workers=2, cpu_decode_fraction=0.5, reference=True)
    with pytest.raises(ValueError, match="cpu_decode_fraction must be a share"):
        _loader(planner, source, workers=2, cpu_decode_fraction=2.0)
    with pytest.raises(ValueError, match="row-storage|codec store"):
        from stable_pretraining.tests.unit.loader.test_cuda_stages import _image_ds

        PlanLoader.from_dataset(
            _image_ds(tmp_path / "rows"), 4, device="cuda", cpu_decode_fraction=0.5
        )


# -- adaptive ("auto") -----------------------------------------------------------------------------------------------


def _dual(planner, source, split, ctrl, hybrid):
    return PlanBatches(
        planner,
        source,
        BATCH,
        55,
        ctrl,
        "image",
        False,
        False,
        0,
        "torch",
        None,
        "dual",
        hybrid,
        True,
        split,
    )


@use_fake_cuda
@pytest.mark.parametrize("share, kind", [(0.0, "codec"), (1.0, "hybrid")])
def test_an_adaptive_worker_follows_the_share_the_main_process_sets(
    tmp_path, share, kind
):
    planner, source = _jpeg(tmp_path)
    loader = _loader(planner, source, workers=2, cpu_decode_fraction="auto")
    split = loader.decode_split
    assert split.adaptive and loader.offload_share() == 0.0
    ctrl = make_control(0, 0, 4, shared=False)
    set_share(ctrl, share)
    staged = [
        unpack_staged(s)
        for s in _dual(planner, source, split, ctrl, loader._split_hybrid)
    ]
    assert [s.kind for s in staged] == [kind] * 4


@use_fake_cuda
def test_adaptive_decoding_changes_route_as_the_share_changes(tmp_path):
    planner, source = _jpeg(tmp_path)
    loader = _loader(planner, source, workers=2, cpu_decode_fraction="auto")
    ctrl = make_control(0, 0, BATCHES, shared=False)
    batches = iter(
        _dual(planner, source, loader.decode_split, ctrl, loader._split_hybrid)
    )
    first = [unpack_staged(next(batches)).kind for _ in range(BATCHES // 2)]
    set_share(ctrl, 1.0)
    second = [unpack_staged(next(batches)).kind for _ in range(BATCHES // 2)]
    assert set(first) == {"codec"} and set(second) == {"hybrid"}


def _worker_batches(monkeypatch, planner, source, loader, ctrl):
    """The ``PlanBatches`` of worker 1 of 2 (a spawned worker is a fresh process: nothing warm), with the CPU canvas
    decodes it makes counted. Returns ``(batches, calls)``.
    """
    calls = []
    real = batches_mod.stage_codec_hybrid
    monkeypatch.setattr(
        batches_mod.torch.utils.data,
        "get_worker_info",
        lambda: SimpleNamespace(id=1, num_workers=2),
    )
    monkeypatch.setattr(batches_mod, "_CPU_DECODE_WARM", False)
    monkeypatch.setattr(
        batches_mod,
        "stage_codec_hybrid",
        lambda *a, **k: calls.append(a[5]) or real(*a, **k),
    )
    return _dual(
        planner, source, loader.decode_split, ctrl, loader._split_hybrid
    ), calls


@use_fake_cuda
def test_a_worker_warms_its_cpu_decode_path_once_before_its_first_gpu_batch(
    tmp_path, monkeypatch
):
    """The first CPU decode in a spawned worker takes ~0.5 s (numba and scipy start up in it); if it lands mid-run the
    ordered stream stalls behind it once per worker, and the ``"auto"`` pacer reads the stall as starvation.
    """
    planner, source = _jpeg(tmp_path)
    loader = _loader(planner, source, workers=2, cpu_decode_fraction="auto")
    ctrl = make_control(
        0, 0, BATCHES, shared=False
    )  # share 0: every batch is a GPU (bytes) batch
    batches, calls = _worker_batches(monkeypatch, planner, source, loader, ctrl)
    kinds = [unpack_staged(s).kind for s in batches]
    assert (
        set(kinds) == {"codec"} and calls[0] == 1 and len(calls) == 1
    )  # one warm-up, on this worker's first batch
    assert (
        list(batches) and len(calls) == 1
    )  # a second epoch of the same process does not warm again


@use_fake_cuda
def test_a_worker_whose_first_batch_decodes_on_the_cpu_needs_no_extra_warmup(
    tmp_path, monkeypatch
):
    planner, source = _jpeg(tmp_path)
    loader = _loader(planner, source, workers=2, cpu_decode_fraction="auto")
    ctrl = make_control(0, 0, BATCHES, shared=False)
    set_share(ctrl, 1.0)
    batches, calls = _worker_batches(monkeypatch, planner, source, loader, ctrl)
    assert [unpack_staged(s).kind for s in batches] == ["hybrid"] * (BATCHES // 2)
    assert calls == list(range(1, BATCHES, 2))  # only its own batches, none twice


@use_fake_cuda
def test_the_main_process_does_not_warm_and_a_failed_warmup_is_not_an_error(
    tmp_path, monkeypatch
):
    planner, source = _jpeg(tmp_path)
    loader = _loader(planner, source, workers=2, cpu_decode_fraction="auto")
    ctrl = make_control(0, 0, 2, shared=False)
    monkeypatch.setattr(batches_mod, "_CPU_DECODE_WARM", False)
    calls = []
    monkeypatch.setattr(
        batches_mod, "stage_codec_hybrid", lambda *a, **k: calls.append(a[5])
    )
    list(_dual(planner, source, loader.decode_split, ctrl, loader._split_hybrid))
    assert (
        calls == [] and not batches_mod._CPU_DECODE_WARM
    )  # no worker info: this is the main process
    batches, _ = _worker_batches(monkeypatch, planner, source, loader, ctrl)

    def boom(*a, **k):
        raise RuntimeError("no decoder")

    monkeypatch.setattr(batches_mod, "stage_codec_hybrid", boom)
    assert [unpack_staged(s).kind for s in batches] == ["codec"]


def _auto_run(planner, source, pause):
    loader = _loader(planner, source, workers=2, cpu_decode_fraction="auto")
    try:
        for _ in loader:
            time.sleep(pause)
    finally:
        loader.close()
    return loader.decode_stats(), loader.offload_share()


@use_fake_cuda
def test_auto_stays_on_the_gpu_decoder_for_a_consumer_that_does_no_work(tmp_path):
    planner, source = _jpeg_planner_with(tmp_path, _tf(), n=96)
    stats, share = _auto_run(planner, source, 0.0)
    assert stats == DecodeCounts(cpu=0, gpu=24) and share == 0.0


@use_fake_cuda
def test_auto_hands_batches_to_the_cpu_workers_when_the_training_step_is_slow(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(engine, "OffloadPacer", lambda: OffloadPacer(window=2, up=0.5))
    planner, source = _jpeg_planner_with(tmp_path, _tf(), n=96)
    stats, share = _auto_run(planner, source, 0.08)
    assert stats.total == 24 and stats.cpu >= 8 and share > 0.0


@use_fake_cuda
def test_auto_batches_are_the_same_samples_with_the_same_pixels(tmp_path):
    planner, source = _jpeg(tmp_path)
    ref = list(_loader(planner, source, workers=0))
    loader = _loader(planner, source, workers=2, cpu_decode_fraction="auto")
    got = list(loader)
    loader.close()
    _same(got, ref)
    assert loader.decode_stats().total == BATCHES


# -- explain, analyze and /dev/shm -----------------------------------------------------------------------------------


@use_fake_cuda
def test_explain_shows_the_split_both_decoders_and_what_was_decoded_where(tmp_path):
    planner, source = _jpeg(tmp_path)
    loader = _loader(planner, source, workers=2, cpu_decode_fraction=0.5)
    report = loader.explain()
    text = str(report)
    assert (
        report.decode_split.startswith("cpu_decode_fraction=0.5")
        and "deterministic" in report.decode_split
    )
    assert (
        report.cpu_decode_fast.name == "jpeg_restart.cpu_canvas"
        and report.gpu_decode_fast.name.startswith("jpeg_restart.gpu")
    )
    assert "decode split: cpu_decode_fraction=0.5" in text
    assert (
        "cpu workers: FAST[jpeg_restart.cpu_canvas]" in text
        and "via libjpeg-turbo" in text
    )
    assert "cuda stream: FAST[jpeg_restart.gpu" in text and "gpu_jpeg" in text
    assert any(
        "cpu-routed batches: decode stage FAST[jpeg_restart.cpu_canvas] (cpu)" in s
        for s in report.worker_stages
    )
    assert any(
        s.startswith("cuda-routed batches: decode stage FAST[jpeg_restart.gpu")
        for s in report.main_stages
    )
    assert "decoded so far" not in text
    list(loader)
    loader.close()
    want = _routes(loader)
    assert (
        f"decoded so far: {DecodeCounts(cpu=want.count('cpu'), gpu=want.count('gpu'))}"
        in str(loader.explain())
    )
    assert "cpu share now: 50%" in str(loader.explain())

    auto = str(
        _loader(planner, source, workers=2, cpu_decode_fraction="auto").explain()
    )
    assert (
        "decode split: cpu_decode_fraction='auto' (adaptive, not reproducible" in auto
        and "cpu share now: 0%" in auto
    )


@use_fake_cuda
def test_analyze_counts_the_batches_each_device_decoded(tmp_path):
    planner, source = _jpeg(tmp_path)
    loader = _loader(planner, source, workers=0, cpu_decode_fraction=0.5)
    stats = loader.explain(analyze=True, batches=BATCHES).analyze
    loader.close()
    want = _routes(loader)
    assert (stats.cpu_batches, stats.gpu_batches) == (
        want.count("cpu"),
        want.count("gpu"),
    )
    assert stats.samples == N_IMAGES and stats.decode_ms > 0


@use_fake_cuda
def test_shm_estimate_budgets_compressed_and_decoded_batches(tmp_path):
    planner, source = _jpeg(tmp_path)
    gpu = _loader(planner, source, workers=2).shm_estimate()
    cpu = _loader(planner, source, workers=2, cpu_decode_fraction=1.0).shm_estimate()
    half = _loader(planner, source, workers=2, cpu_decode_fraction=0.5).shm_estimate()
    auto = _loader(
        planner, source, workers=2, cpu_decode_fraction="auto"
    ).shm_estimate()
    assert gpu.cpu_batch_bytes is None and gpu.batch_bytes < cpu.batch_bytes
    assert (
        half.batch_bytes == gpu.batch_bytes and half.cpu_batch_bytes == cpu.batch_bytes
    )
    assert half.cpu_share == 0.5 and auto.cpu_share == 1.0
    assert gpu.peak_bytes < half.peak_bytes < auto.peak_bytes == cpu.peak_bytes
    assert "CPU-decoded" in str(half) and "50% budgeted decoded" in str(half)


def test_estimate_shm_mixes_batch_sizes_by_the_decoded_share():
    plain = estimate_shm(4, 2, 100, ranks=2)
    assert plain.peak_bytes == 2 * 4 * 2 * 100 and plain.mean_batch_bytes == 100
    mixed = estimate_shm(4, 2, 100, ranks=2, cpu_batch_bytes=1000, cpu_share=0.25)
    assert mixed.batches_in_flight == 16 and mixed.cpu_batches_in_flight == 4
    assert (
        mixed.peak_bytes == 12 * 100 + 4 * 1000 and mixed.mean_batch_bytes == 5200 / 16
    )
    assert (
        estimate_shm(4, 2, 100, ranks=2, cpu_batch_bytes=1000, cpu_share=1.0).peak_bytes
        == 16 * 1000
    )
    assert (
        estimate_shm(4, 2, 100, ranks=2, cpu_batch_bytes=1000, cpu_share=0.0).peak_bytes
        == 16 * 100
    )
    tight = dataclasses.replace(mixed, free_bytes=5000)
    assert tight.tight and "workers * prefetch is at most" in tight.advice()


# -- H.264 and JPEG video stores -------------------------------------------------------------------------------------
# torchcodec is imported inside the fixtures so a host without it still collects the tests above.

pytest.importorskip("lance")
pytest.importorskip("av")

pytest.importorskip("stable_datasets")

from stable_datasets.core.schema import (  # noqa: E402
    DatasetInfo,
    DatasetSource,
    Features,
    Value,
    Version,
    Video,
    VideoStorage,
)
from stable_datasets.core.splits import SplitGenerator  # noqa: E402
from stable_datasets.core.utils import BaseDatasetBuilder  # noqa: E402


_CLIP_SOURCES: list = []


class _ClipVideos(BaseDatasetBuilder):
    """Two synthetic clips (landscape, then portrait) for the video decode-split tests."""

    VERSION = Version("0.1.0")
    SOURCE = DatasetSource(
        homepage="https://example.com", assets={}, citation="synthetic test videos"
    )

    def _info(self):
        return DatasetInfo(
            features=Features({"video": Video(), "label": Value("int64")})
        )

    def _split_generators(self):
        return [SplitGenerator(name="train", gen_kwargs={})]

    def _iter_examples(self):
        for i, path in enumerate(_CLIP_SOURCES):
            yield str(i), {"video": str(path), "label": 10 + i}


def _clip_store(sources, cache, storage):
    _CLIP_SOURCES[:] = list(sources)
    return _ClipVideos(split="train", processed_cache_dir=cache, storage=storage)


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    pytest.importorskip("torchcodec")
    d = tmp_path_factory.mktemp("src")
    made = []
    for i, (size, secs) in enumerate([("320x240", 3), ("240x320", 4)]):
        path = d / f"v{i}.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=size={size}:rate=30",
                "-t",
                str(secs),
                "-pix_fmt",
                "yuv420p",
                str(path),
            ],
            check=True,
        )
        made.append(path)
    return made


@pytest.fixture(scope="module")
def mp4(sources, tmp_path_factory):
    return _clip_store(
        sources,
        tmp_path_factory.mktemp("proc_h264"),
        VideoStorage(fps=7.5, short_edge_px=96),
    )


@pytest.fixture(scope="module")
def jpeg(sources, tmp_path_factory):
    return _clip_store(
        sources,
        tmp_path_factory.mktemp("proc_jpeg"),
        VideoStorage(codec="jpeg", fps=7.5, short_edge_px=96),
    )


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
FRAMES = {"frames": 4, "stride": 2}


@pytest.fixture
def video_cuda_decoder_is_cpu(monkeypatch, fake_cuda):  # noqa: F811
    """No Triton off a GPU: CUDA video decode entries run the CPU decoder and count their calls (in this process).

    ``decode_batch`` looks up ``stable_datasets.codecs.registry.DECODE``, not this package's ``FAST`` table. The
    stub patches both so construction-time ``FAST`` mirrors and runtime decode agree.
    """
    calls = []
    from stable_pretraining.data.pipeline.kernels import registry as fast_registry
    from stable_datasets.codecs.registry import ensure_decode_paths

    import stable_datasets.codecs.registry as sds_registry

    fast_registry.ensure_builtin_fast_paths()
    ensure_decode_paths()

    def _stub_cuda(cpu_fn):
        def cuda_fn(plan, binding, buf, piece_start, *, device="cuda", prepared=None):
            calls.append(len(plan))
            if prepared is None:
                return cpu_fn(plan, binding, buf, piece_start, device="cpu")
            try:
                return cpu_fn(
                    plan, binding, buf, piece_start, device="cpu", prepared=prepared
                )
            except TypeError:
                return cpu_fn(plan, binding, buf, piece_start, device="cpu")

        return cuda_fn

    targets = ("h264", "video-jpeg")
    for key, entry in list(sds_registry.DECODE.items()):
        codec, sig, device = key
        if device != "cuda" or codec not in targets:
            continue
        cpu_entry = sds_registry.DECODE.get((codec, sig, "cpu"))
        if cpu_entry is None:
            continue
        monkeypatch.setitem(
            sds_registry.DECODE,
            key,
            dataclasses.replace(
                entry,
                fn=_stub_cuda(cpu_entry.fn),
                prepare=None,
                available=None,
            ),
        )

    for key, entry in list(fast_registry.FAST.items()):
        stage, codec, sig, device = key
        if stage != "decode" or device != "cuda" or codec not in targets:
            continue
        cpu_entry = fast_registry.FAST.get(("decode", codec, sig, "cpu"))
        if cpu_entry is None:
            continue
        monkeypatch.setitem(
            fast_registry.FAST,
            key,
            dataclasses.replace(
                entry,
                fn=_stub_cuda(cpu_entry.fn),
                prepare=None,
                available=None,
            ),
        )
    return calls


def _video_tf():
    return T.Compose(
        T.RandomResizedCrop((24, 24), scale=(0.3, 1.0)), T.Flip(p=0.5), T.Normalize()
    )


def _video_loader(ds, batch_size=2, **kw):
    """Eight batches of random clips of the two test videos (``Uniform`` draws them deterministically from the seed)."""
    kw = {
        "transforms": _video_tf(),
        "sampler": Uniform(),
        "batches": 8,
        "seed": 5,
        "device": "cuda",
        **FRAMES,
        **kw,
    }
    kw.setdefault("pin_memory", False)
    return PlanLoader.from_dataset(ds, batch_size, **kw)


@needs_ffmpeg
@pytest.mark.parametrize("kind", ["uniform", "epoch"])
def test_explicit_sampler_opens_a_video_store(mp4, kind):
    """A ``VideoStorage`` session accepts this package's ``Uniform`` and ``EpochSampler`` and yields a clip."""
    sampler = Uniform() if kind == "uniform" else EpochSampler(shuffle=True, seed=1)
    opened = PlanLoader.from_dataset(
        mp4,
        1,
        transforms=_video_tf(),
        sampler=sampler,
        seed=1,
        device="cpu",
        pin_memory=False,
        **FRAMES,
    )
    assert opened._dataset_spec is None
    assert opened.sampler is sampler
    if kind == "epoch":
        assert len(opened) >= 1
    opened.close()
    loader = PlanLoader.from_dataset(
        mp4,
        1,
        transforms=_video_tf(),
        sampler=sampler,
        seed=1,
        device="cpu",
        pin_memory=False,
        batches=1,
        **FRAMES,
    )
    got = list(loader)
    loader.close()
    assert len(got) == 1
    assert torch.isfinite(got[0]["video"].float()).all()


def _video_same(got, ref, atol):
    assert len(got) == len(ref) >= 1
    for a, b in zip(got, ref):
        assert a["video"].shape == b["video"].shape
        va, vb = a["video"].float().cpu(), b["video"].float().cpu()
        assert (va - vb).abs().max() <= atol


@needs_ffmpeg
@pytest.mark.parametrize("workers", [0, 2])
def test_h264_store_splits_decoding_between_pyav_workers_and_the_gpu_decoder(
    mp4, video_cuda_decoder_is_cpu, workers
):  # noqa: F811
    ref = list(_video_loader(mp4, workers=0))
    n = len(ref)
    assert n == 8
    video_cuda_decoder_is_cpu.clear()
    loader = _video_loader(mp4, workers=workers, cpu_decode_fraction=0.5)
    assert loader.codec_stage == "bytes" and loader._split_hybrid is not None
    got = list(loader)
    loader.close()
    _video_same(got, ref, atol=1e-4)
    want = [loader.decode_split.fixed(b, 0, 0) for b in range(n)]
    assert loader.decode_stats() == DecodeCounts(cpu=sum(want), gpu=n - sum(want))
    assert 0 < sum(want) < n
    assert len(video_cuda_decoder_is_cpu) == n - sum(
        want
    )  # the GPU decoder saw only its own batches


@needs_ffmpeg
def test_a_resize_only_video_pipeline_says_no_fused_cuda_view_stage_matches_it(
    mp4, video_cuda_decoder_is_cpu
):  # noqa: F811
    resize = T.Compose(T.Resize((16, 16)))
    assert (
        _video_loader(mp4, transforms=resize, workers=0).decode_split is None
    )  # GPU-only decode is unaffected
    with pytest.raises(ValueError) as err:
        _video_loader(mp4, transforms=resize, workers=2, cpu_decode_fraction=0.5)
    message = str(err.value)
    assert (
        "no fused CUDA view stage" in message
        and "Resize" in message
        and "video CUDA view kernel" in message
    )


@needs_ffmpeg
def test_h264_workers_ship_bytes_or_decoded_clips_and_report_both_backends(
    mp4, video_cuda_decoder_is_cpu
):  # noqa: F811
    loader = _video_loader(mp4, workers=2, cpu_decode_fraction=0.5)
    staged = _staged(loader, 8)
    loader.close()
    assert {s.kind for s in staged} == {"hybrid", "codec"}
    for s in staged:
        check_worker_stage_cpu(s, stage="test")
    text = str(loader.explain())
    assert "decode split: cpu_decode_fraction=0.5" in text
    assert "FAST[video.h264_cpu_av]" in text and "via PyAV" in text
    assert "FAST[video.h264_gpu_triton]" in text and "gpu_h264" in text


@needs_ffmpeg
def test_h264_resume_is_exact_across_worker_counts_with_a_fixed_share(
    mp4, video_cuda_decoder_is_cpu
):  # noqa: F811
    def loader(
        **kw,
    ):  # an epoch of 2 one-clip batches: one decodes on the CPU, the other on the GPU decoder
        return _video_loader(
            mp4,
            1,
            sampler=EpochSampler(shuffle=True, seed=1),
            batches=None,
            cpu_decode_fraction=0.5,
            **kw,
        )

    ref = list(loader(workers=0))
    assert len(ref) == 2
    first = loader(workers=2)
    it = iter(first)
    head = next(it)
    state = first.state_dict()
    first.close()
    resumed = loader(workers=0)
    resumed.load_state_dict(state)
    tail = list(resumed)
    resumed.close()
    _video_same([head, *tail], ref, atol=0)
    # the clip of step 1 decodes where it always did, whichever worker count resumed
    assert resumed.decode_stats().cpu == int(resumed.decode_split.fixed(1, 0, 0))


@needs_ffmpeg
def test_h264_cpu_decode_one_matches_the_gpu_decoder_within_a_level(
    mp4, video_cuda_decoder_is_cpu
):  # noqa: F811
    ref = list(_video_loader(mp4, workers=0))
    loader = _video_loader(mp4, workers=2, cpu_decode_fraction=1.0)
    assert loader.codec_stage == "hybrid" and loader._hybrid.modality == "video"
    got = list(loader)
    loader.close()
    _video_same(got, ref, atol=1e-4)
    assert loader.decode_stats() == DecodeCounts(cpu=len(ref), gpu=0)


@needs_ffmpeg
@pytest.mark.parametrize("workers", [0, 2])
def test_jpeg_video_store_splits_decoding_and_matches_pure_gpu_decode(
    jpeg, video_cuda_decoder_is_cpu, workers
):  # noqa: F811
    ref = list(_video_loader(jpeg, workers=0))
    loader = _video_loader(jpeg, workers=workers, cpu_decode_fraction=0.5)
    got = list(loader)
    loader.close()
    _video_same(got, ref, atol=1e-4)
    stats = loader.decode_stats()
    assert stats.cpu >= 1 and stats.gpu >= 1 and stats.total == len(ref)
    assert "video.jpeg_cpu_canvas" in str(loader.explain())


@needs_ffmpeg
def test_auto_decodes_clips_of_either_codec_to_the_same_values(
    mp4, video_cuda_decoder_is_cpu
):  # noqa: F811
    ref = list(_video_loader(mp4, workers=0))
    loader = _video_loader(mp4, workers=2, cpu_decode_fraction="auto")
    got = list(loader)
    loader.close()
    _video_same(got, ref, atol=1e-4)
    assert loader.decode_stats().total == len(ref)


# -- real GPU --------------------------------------------------------------------------------------------------------


@needs_cuda
@pytest.mark.gpu
@pytest.mark.parametrize("cpu_decode_fraction", [0.5, "auto"])
def test_a_real_gpu_decodes_the_gpu_share_next_to_cpu_workers(
    tmp_path, cpu_decode_fraction
):
    planner, source = _jpeg(tmp_path)
    ref = [
        {k: v.cpu() if hasattr(v, "cpu") else v for k, v in b.items()}
        for b in _loader(planner, source, workers=0)
    ]
    loader = _loader(
        planner, source, workers=2, cpu_decode_fraction=cpu_decode_fraction
    )
    got = [
        {k: v.cpu() if hasattr(v, "cpu") else v for k, v in b.items()} for b in loader
    ]
    loader.close()
    _same(got, ref, atol=1e-4)
    assert loader.decode_stats().total == BATCHES
