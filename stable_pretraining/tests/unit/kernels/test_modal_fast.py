"""Fast paths for 1D time-series / audio modalities: device staging, fused ``ts1d`` kernels, and loader partial reads."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import stable_pretraining.data.pipeline.kernels.timeseries as ts_fast
from stable_pretraining.data.pipeline import (
    Compose,
    GaussianNoise,
    InstanceNorm1D,
    NanFill,
    PatchMask1D,
    RandomCrop1D,
    RandomScale,
    compile_pipeline,
)
from stable_pretraining.data.pipeline.kernels import lookup_fast
import math
from stable_pretraining.data.pipeline.timeseries import (
    _MASK32,
    _stateless_randn,
    _stateless_randn_at,
)
from stable_datasets.codecs import Chunks
from stable_datasets.codecs.chunks import encode as encode_chunks
from stable_pretraining.data.loader import EpochSampler, PlanLoader, Planner, Records
from stable_datasets.storage.sources import LocalSource
from stable_pretraining.tests.unit.kernels._modal_cases import MODAL_CASES
from stable_pretraining.data.pipeline import (
    Compose,
    FreqMask,
    GaussianNoise,
    InstanceNorm1D,
    LogMelSpectrogram,
    NanFill,
    RandomCrop1D,
    RandomGain,
    TimeMask,
    compile_pipeline,
)


needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device"
)


def _window(b=8, t=128, c=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, t, c, generator=g) * 3.0 + 2.0
    x[1, 10:14, 2] = float("nan")
    x[4, 90:100, :] = float("nan")
    return x


def _chain(norm=True, flatten=True, **mask):
    return Compose(
        NanFill(0.0),
        *([InstanceNorm1D(weight=1.5, bias=0.25)] if norm else []),
        GaussianNoise(0.05, p=0.6),
        RandomScale((0.8, 1.2), p=0.7, per_channel=True),
        PatchMask1D(
            16, keep_ratio=0.25, flatten=flatten, mask_target="keep_idx", **mask
        ),
        warn_fusion_breaks=False,
    )


def _draw(chain, x, seed=1):
    compiled = compile_pipeline(chain, input_keys=["series"], warn_fusion_breaks=False)
    shapes = {"series": np.full((x.shape[0], 1), x.shape[1], np.int64)}
    return compiled.draw(np.random.default_rng(seed), shapes)


def _kernel(device="cpu"):
    return lookup_fast("view", "ts1d", ("ts1d.window_norm_aug",), device).fn


@pytest.mark.parametrize(
    ("norm", "flatten", "block_bytes"), [(True, True, 1 << 20), (False, False, 1)]
)
def test_the_kept_patches_and_their_statistics_finish_to_the_same_batch(
    norm, flatten, block_bytes, monkeypatch
):
    monkeypatch.setattr(ts_fast, "_BLOCK_BYTES", block_bytes)
    chain = _chain(norm=norm, flatten=flatten)
    x = _window()
    params = _draw(chain, x)
    ops = tuple(chain.ops)
    whole = _kernel()({"series": x}, ops, params)
    kept, split_params = ts_fast.gather_kept(x, ops, params)
    assert (
        kept.shape[1] == whole["series"].shape[1] * 16 and kept.shape[2] == x.shape[2]
    )
    assert kept.numel() == x.numel() // 4
    got = _kernel()({"series": kept}, ops, split_params)
    torch.testing.assert_close(got["series"], whole["series"], atol=2e-5, rtol=2e-5)
    assert torch.equal(got["keep_idx"], whole["keep_idx"])


@pytest.mark.parametrize(
    "chain",
    [
        Compose(NanFill(0.0), InstanceNorm1D(), warn_fusion_breaks=False),
        Compose(
            RandomCrop1D(64),
            NanFill(0.0),
            PatchMask1D(16, keep_ratio=0.25),
            warn_fusion_breaks=False,
        ),
        Compose(
            NanFill(0.0),
            PatchMask1D(16, keep_ratio=0.25),
            GaussianNoise(0.1, p=1.0),
            warn_fusion_breaks=False,
        ),
    ],
    ids=["no-mask", "crop-in-chain", "mask-not-last"],
)
def test_other_chains_are_not_split(chain):
    x = _window()
    assert ts_fast.gather_kept(x, tuple(chain.ops), _draw(chain, x)) is None


class _Transfers:
    """Host-to-device copies and device uploads from Python while a kernel runs (``meta`` stands in for a device)."""

    def __init__(self, monkeypatch):
        self.calls: list[str] = []
        real_to, real_tensor, real_as_tensor = (
            torch.Tensor.to,
            torch.tensor,
            torch.as_tensor,
        )

        def to(me, *args, **kwargs):
            target = (
                args[0]
                if args and not isinstance(args[0], torch.dtype)
                else kwargs.get("device")
            )
            if (
                target is not None
                and torch.device(target).type == "meta"
                and me.device.type != "meta"
            ):
                self.calls.append("Tensor.to")
            return real_to(me, *args, **kwargs)

        def tensor(*args, **kwargs):
            if (
                kwargs.get("device") is not None
                and torch.device(kwargs["device"]).type == "meta"
            ):
                self.calls.append("torch.tensor")
            return real_tensor(*args, **kwargs)

        def as_tensor(*args, **kwargs):
            if (
                kwargs.get("device") is not None
                and torch.device(kwargs["device"]).type == "meta"
            ):
                self.calls.append("torch.as_tensor")
            return real_as_tensor(*args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "to", to)
        monkeypatch.setattr(torch, "tensor", tensor)
        monkeypatch.setattr(torch, "as_tensor", as_tensor)


@pytest.mark.parametrize("masked", [False, True])
def test_every_parameter_of_the_chain_reaches_the_device_in_one_copy(
    masked, monkeypatch
):
    chain = (
        _chain() if masked else Compose(*_chain().ops[:-1], warn_fusion_breaks=False)
    )
    x = _window()
    params = _draw(chain, x)
    batch = {"series": torch.empty(x.shape, device="meta")}
    transfers = _Transfers(monkeypatch)
    out = ts_fast.window_norm_aug(batch, tuple(chain.ops), params)
    assert out["series"].device.type == "meta"
    assert transfers.calls == ["Tensor.to"], transfers.calls


@needs_cuda
@pytest.mark.gpu
@pytest.mark.parametrize("masked", [False, True])
def test_the_cuda_chain_never_synchronises_the_stream(masked):
    chain = (
        _chain() if masked else Compose(*_chain().ops[:-1], warn_fusion_breaks=False)
    )
    x = _window(b=16, t=256)
    params = _draw(chain, x)
    ops = tuple(chain.ops)
    want = _kernel()({"series": x}, ops, params)
    split = ts_fast.gather_kept(x, ops, params) if masked else None
    src, p = (split[0], split[1]) if split else (x, params)
    dev = torch.device("cuda")
    src = src.to(dev)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        got = _kernel("cuda")({"series": src}, ops, p)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    torch.testing.assert_close(
        got["series"].cpu(), want["series"], atol=2e-5, rtol=2e-5, equal_nan=True
    )


def _batch(b=6, t=96, c=5, nans=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, t, c, generator=g) * 3.0 + 2.0
    if nans:
        x[1, 10:14, 2] = float("nan")
        x[4, 80:90, :] = float("nan")
    return {"series": x}


def _check(chain, batch, *, seed=1, atol=2e-5, patch=False):
    compiled = compile_pipeline(chain, input_keys=list(batch), warn_fusion_breaks=False)
    shapes = {
        "series": np.full(
            (batch["series"].shape[0], 1), batch["series"].shape[1], np.int64
        )
    }
    params = compiled.draw(np.random.default_rng(seed), shapes)
    before = batch["series"].clone()
    ref = compiled.apply_batch(batch, params, reference=True)
    got = compiled.apply_batch(batch, params)
    entry = lookup_fast("view", "ts1d", ("ts1d.window_norm_aug",), "cpu")
    direct = entry.fn(batch, tuple(chain.ops), params)
    for out in (got, direct):
        assert out.keys() == ref.keys()
        for k in ref:
            if ref[k].is_floating_point():
                torch.testing.assert_close(
                    out[k], ref[k], atol=atol, rtol=atol, equal_nan=True
                )
            else:
                assert torch.equal(out[k], ref[k])
    assert torch.equal(batch["series"].nan_to_num(7.0), before.nan_to_num(7.0)), (
        "the input must not be modified"
    )
    return ref


CHAINS = {
    "norm_noise_scale": lambda: Compose(
        NanFill(0.0),
        InstanceNorm1D(),
        GaussianNoise(0.05, p=0.6),
        RandomScale((0.8, 1.2), p=0.7, per_channel=True),
        warn_fusion_breaks=False,
    ),
    "weights_and_bias": lambda: Compose(
        NanFill(1.5),
        InstanceNorm1D(weight=(1.0, 2.0, 0.5, 1.5, 3.0), bias=0.25),
        RandomScale((0.5, 2.0), p=1.0),
        GaussianNoise((0.01, 0.2), p=1.0),
        warn_fusion_breaks=False,
    ),
    "noise_before_scale": lambda: Compose(
        GaussianNoise(0.3, p=1.0),
        RandomScale((0.5, 1.5), p=1.0, per_channel=True),
        warn_fusion_breaks=False,
    ),
    "two_noises": lambda: Compose(
        InstanceNorm1D(),
        GaussianNoise(0.1, p=0.5),
        RandomScale((0.9, 1.1), p=1.0),
        GaussianNoise(0.2, p=0.5),
        warn_fusion_breaks=False,
    ),
    "only_normalise": lambda: Compose(
        NanFill(0.0), InstanceNorm1D(), warn_fusion_breaks=False
    ),
}


@pytest.mark.parametrize(
    ("name", "block_bytes"),
    [
        ("norm_noise_scale", 1),
        ("weights_and_bias", 3 * 96 * 5 * 4),
        ("noise_before_scale", 1 << 20),
        ("two_noises", 1),
        ("only_normalise", 1 << 20),
    ],
)
def test_fused_run_matches_the_reference_ops(name, block_bytes, monkeypatch):
    monkeypatch.setattr(ts_fast, "_BLOCK_BYTES", block_bytes)
    _check(CHAINS[name](), _batch())


@pytest.mark.parametrize(("flatten", "block_size"), [(True, None), (False, 2)])
def test_patch_mask_is_fused_after_the_pointwise_ops(flatten, block_size, monkeypatch):
    monkeypatch.setattr(ts_fast, "_BLOCK_BYTES", 2 * 96 * 5 * 4)
    chain = Compose(
        NanFill(0.0),
        InstanceNorm1D(),
        GaussianNoise(0.05, p=0.6),
        RandomScale((0.8, 1.2), p=0.7, per_channel=True),
        PatchMask1D(
            8,
            keep_ratio=0.5,
            block_size=block_size,
            flatten=flatten,
            mask_target="keep_idx",
        ),
        warn_fusion_breaks=False,
    )
    ref = _check(chain, _batch())
    assert ref["series"].shape == ((6, 6, 5 * 8) if flatten else (6, 6, 5, 8))
    assert (
        ref["keep_idx"].shape == (6, 6 * (block_size or 1))
        or ref["keep_idx"].shape[1] % 6 == 0
    )


def test_patch_mask_without_normalisation_or_noise():
    chain = Compose(PatchMask1D(16, num_keep=3), warn_fusion_breaks=False)
    _check(chain, _batch(t=96))


def test_noise_at_kept_elements_equals_the_dense_noise():
    seeds = torch.tensor([3, 4_000_000, 2**31 - 2], dtype=torch.int64)
    for shape in [(3, 64, 5), (3, 33), (3, 100, 1)]:
        dense = _stateless_randn(shape, seeds, device="cpu", dtype=torch.float32)
        per_sample = int(np.prod(shape[1:]))
        idx = torch.stack(
            [torch.randperm(per_sample)[: min(per_sample, 40)] for _ in range(3)]
        )
        at = _stateless_randn_at(idx, per_sample, seeds, dtype=torch.float32)
        torch.testing.assert_close(
            at, dense.reshape(3, -1).gather(1, idx), atol=1e-6, rtol=1e-6
        )


def _noise_with_int64_arithmetic(shape, seeds):
    """The stream as first defined (int64 Murmur3 finalizer, Box-Muller): the contract the int32 version keeps."""

    def mix(z):
        z = ((z ^ (z >> 16)) * 0x85EBCA6B) & _MASK32
        z = ((z ^ (z >> 13)) * 0xC2B2AE35) & _MASK32
        return (z ^ (z >> 16)) & _MASK32

    per = math.prod(shape[1:])
    half = (per + 1) // 2
    idx = (torch.arange(half, dtype=torch.int64) & 0x7FFFFFFF).unsqueeze(0)
    s = (seeds & _MASK32).unsqueeze(1)
    k1 = (s ^ ((idx * 0x9E3779B1) & _MASK32)) & _MASK32
    k2 = (
        ((s + 0x7F4A7C15) & _MASK32) ^ (((idx + half) * 0x85EBCA6B) & _MASK32)
    ) & _MASK32
    u1 = (mix(k1).to(torch.float32) + 0.5) * (1.0 / 4294967296.0)
    u2 = (mix(k2).to(torch.float32) + 0.5) * (1.0 / 4294967296.0)
    r = torch.sqrt(-2.0 * torch.log(u1))
    theta = (2.0 * math.pi) * u2
    return torch.cat([r * torch.cos(theta), r * torch.sin(theta)], dim=1)[
        :, :per
    ].reshape(shape)


@pytest.mark.parametrize("shape", [(4, 1000, 3), (4, 17)])
def test_noise_stream_is_unchanged_by_the_int32_arithmetic(shape):
    seeds = torch.tensor([5, 123456789, 2**31 - 2, 77], dtype=torch.int64)[: shape[0]]
    got = _stateless_randn(shape, seeds, device="cpu", dtype=torch.float32)
    torch.testing.assert_close(
        got, _noise_with_int64_arithmetic(shape, seeds), atol=0, rtol=0
    )
    one = _stateless_randn(shape[1:], seeds[1], device="cpu", dtype=torch.float32)
    torch.testing.assert_close(one, got[1], atol=0, rtol=0)


def test_crop_then_fused_run_matches_the_reference():
    chain = Compose(
        RandomCrop1D(64),
        NanFill(0.0),
        InstanceNorm1D(),
        GaussianNoise(0.1, p=1.0),
        PatchMask1D(16, keep_ratio=0.5, mask_target="keep_idx"),
        warn_fusion_breaks=False,
    )
    _check(chain, _batch(t=96))


def _write_1d_chunk_store(
    tmp_path,
    arrays: list[np.ndarray],
    chunk: tuple[int, ...],
    compression: str = "zstd",
):
    encoded = [encode_chunks(a, chunk=chunk, compression=compression) for a in arrays]
    path = tmp_path / "chunks_1d.bin"
    blobs = [b"".join(chunks) for chunks, _ in encoded]
    pos = np.cumsum([0] + [len(b) for b in blobs[:-1]], dtype=np.int64)
    path.write_bytes(b"".join(blobs))
    metas = [m for _, m in encoded]
    meta = {
        "shape": np.array([m["shape"] for m in metas], np.int64),
        "chunk": np.array([m["chunk"] for m in metas], np.int64),
    }
    sizes = [
        np.array([len(c) for c in chunks], dtype=np.int64) for chunks, _ in encoded
    ]
    off = np.cumsum([0] + [len(s) for s in sizes], dtype=np.int64)
    records = Records(
        [str(path)],
        np.zeros(len(arrays), np.int64),
        pos,
        meta,
        np.concatenate(sizes).astype(np.int64),
        off,
        {"dtype": arrays[0].dtype.str, "compression": compression},
    )
    return records, LocalSource(records.files)


# ---------------------------------------------------------------------------
# 1. 1D partial-read pushdown through PlanLoader + Chunks
# ---------------------------------------------------------------------------


class TestPartialReadPushdown1D:
    def test_1d_waveform_chunk_partial_read_pushdown(self, tmp_path):
        rng = np.random.default_rng(0)
        # 8 waveforms of length 8192 chunked into 512-sample chunks (16 chunks each)
        wavs = [rng.standard_normal(8192).astype(np.float32) for _ in range(8)]
        records, source = _write_1d_chunk_store(
            tmp_path, wavs, chunk=(512,), compression="zlib"
        )

        chain = Compose(
            RandomCrop1D(1024, time_axis=0, source="audio"),
            RandomGain((-4.0, 4.0), p=1.0, source="audio"),
            LogMelSpectrogram(
                sample_rate=16000, n_fft=256, hop_length=128, n_mels=40, source="audio"
            ),
        )
        sampler = EpochSampler(num_samples=len(wavs), shuffle=False)
        planner = Planner(Chunks(), records, chain, sampler=sampler)

        fast_loader = PlanLoader(
            planner, source, batch_size=4, seed=42, key="audio", reference=False
        )
        ref_loader = PlanLoader(
            planner, source, batch_size=4, seed=42, key="audio", reference=True
        )

        fast_batches = list(fast_loader)
        ref_batches = list(ref_loader)
        assert len(fast_batches) == 2
        for fb, rb in zip(fast_batches, ref_batches):
            torch.testing.assert_close(fb["audio"], rb["audio"], atol=1e-5, rtol=1e-5)

        rep_fast = fast_loader.explain(analyze=True, batches=2)
        rep_ref = ref_loader.explain(analyze=True, batches=2)
        assert rep_fast.analyze is not None and rep_ref.analyze is not None
        # Window 1024 inside 8192 touches at most 3 of 16 chunks (~19% of chunks & bytes)
        assert rep_fast.analyze.decoded_units < rep_ref.analyze.decoded_units
        assert rep_fast.analyze.bytes_read < rep_ref.analyze.bytes_read
        assert rep_fast.analyze.unit_ratio < 0.30
        assert rep_fast.analyze.byte_ratio < 0.30

    def test_2d_multichannel_timeseries_chunk_partial_read_pushdown(self, tmp_path):
        rng = np.random.default_rng(1)
        # 6 recordings of shape (T=4096, C=12) chunked into (256, 12) (16 chunks each)
        series = [rng.standard_normal((4096, 12)).astype(np.float32) for _ in range(6)]
        records, source = _write_1d_chunk_store(
            tmp_path, series, chunk=(256, 12), compression="zlib"
        )

        chain = Compose(
            RandomCrop1D(384, time_axis=0, source="series"),
            NanFill(strategy="ffill", time_axis=0, source="series"),
            InstanceNorm1D(time_axis=0, source="series"),
        )
        planner = Planner(
            Chunks(),
            records,
            chain,
            sampler=EpochSampler(num_samples=len(series), shuffle=False),
        )

        fast_loader = PlanLoader(
            planner, source, batch_size=3, seed=7, key="series", reference=False
        )
        ref_loader = PlanLoader(
            planner, source, batch_size=3, seed=7, key="series", reference=True
        )

        for fb, rb in zip(fast_loader, ref_loader):
            # Chunks codec prepends a leading singleton axis for N-D chunked arrays -> (B, 1, T_crop, C)
            assert fb["series"].shape == (3, 1, 384, 12)
            torch.testing.assert_close(fb["series"], rb["series"], atol=1e-5, rtol=1e-5)

        rep_fast = fast_loader.explain(analyze=True, batches=2)
        rep_ref = ref_loader.explain(analyze=True, batches=2)
        assert rep_fast.analyze.decoded_units < rep_ref.analyze.decoded_units
        assert rep_fast.analyze.bytes_read < rep_ref.analyze.bytes_read
        assert rep_fast.analyze.unit_ratio < 0.30
        assert rep_fast.analyze.byte_ratio < 0.30


# ---------------------------------------------------------------------------
# 2. Registry-dispatched audio / 1D fast paths vs the reference executor
# ---------------------------------------------------------------------------

AUDIO_TS_CASES = [c for c in MODAL_CASES if c[1] in ("audio", "ts1d")]


def _assert_batches_close(got: dict, want: dict, *, atol: float = 1e-5):
    assert got.keys() == want.keys()
    for k, w in want.items():
        if isinstance(w, torch.Tensor) and w.is_floating_point():
            torch.testing.assert_close(got[k], w, atol=atol, rtol=atol, equal_nan=True)
        else:
            assert torch.equal(got[k], w), k


class TestFastPathsEquivalence:
    @pytest.mark.parametrize(
        "name,codec,sig,build", AUDIO_TS_CASES, ids=[c[0] for c in AUDIO_TS_CASES]
    )
    def test_apply_batch_matches_reference_eager_and_compiled(
        self, name, codec, sig, build
    ):
        pipe, batch, shapes = build()
        compiled = compile_pipeline(
            pipe, input_keys=list(batch), warn_fusion_breaks=False
        )
        params = compiled.draw(np.random.default_rng(123), shapes)

        ref = compiled.apply_batch(batch, params, reference=True)
        via_registry = compiled.apply_batch(batch, params)
        _assert_batches_close(via_registry, ref)

        entry = lookup_fast("view", codec, sig, "cpu")
        direct = entry.fn(batch, tuple(pipe.ops), params, compile=False)
        _assert_batches_close(direct, ref)
        fused = entry.fn(batch, tuple(pipe.ops), params, compile=True)
        _assert_batches_close(fused, ref, atol=1e-4)

    def test_audio_batch_dispatches_to_fast_entry_not_slot_executor(self, monkeypatch):
        pipe, batch, shapes = MODAL_CASES[1][3]()
        compiled = compile_pipeline(
            pipe, input_keys=list(batch), warn_fusion_breaks=False
        )
        params = compiled.draw(np.random.default_rng(0), shapes)

        def _boom(*a, **k):
            raise AssertionError("fast path was not used")

        monkeypatch.setattr(
            "stable_pretraining.data.pipeline.compiler._run_steps_batch", _boom
        )
        compiled.apply_batch(batch, params)

    @pytest.mark.gpu
    def test_gpu_fast_path_parity(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA device required for GPU benchmark")

        pipe = Compose(
            RandomCrop1D(12000, time_axis=-1, source="audio"),
            RandomGain((-6.0, 6.0), p=1.0, source="audio"),
            GaussianNoise(0.01, p=1.0, source="audio"),
            LogMelSpectrogram(
                sample_rate=16000,
                n_fft=400,
                hop_length=160,
                n_mels=80,
                source="audio",
                target="mel",
            ),
            TimeMask(10, num_masks=2, p=1.0, source="mel"),
            FreqMask(8, num_masks=2, p=1.0, source="mel"),
        )
        wav = torch.randn(64, 16000)
        compiled = compile_pipeline(
            pipe, input_keys=["audio"], warn_fusion_breaks=False
        )
        params = compiled.draw(
            np.random.default_rng(0), {"audio": np.full((64, 1), 16000, dtype=np.int64)}
        )
        out_cpu = compiled.apply_batch({"audio": wav}, params)["mel"]
        out_gpu = compiled.apply_batch({"audio": wav.cuda()}, params)["mel"]
        assert out_gpu.is_cuda
        torch.testing.assert_close(out_gpu.cpu(), out_cpu, atol=1e-4, rtol=1e-4)
