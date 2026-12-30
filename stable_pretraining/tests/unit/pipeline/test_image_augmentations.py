"""Image augmentations (geometric, erasing, pixel ops, image ``GaussianNoise``, ``RandAugment``).

Every op is one class that runs per sample, batched on torch tensors (CPU, and the real GPU wherever there is one; the
CUDA loader path is exercised in ``test_augmentation_loaders``) and natively on JAX arrays. Checked here: single-sample vs batched equivalence, uint8 vs
float handling, agreement with ``torchvision.transforms.v2.functional`` for the same drawn parameters, JAX vs torch,
and the validation / determinism contract.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import stable_pretraining.data.pipeline as T
from stable_pretraining.tests.unit.kernels import _image_triton_checks as triton_checks
from stable_pretraining.tests.support.cuda_flags import REAL_CUDA
from stable_pretraining.tests.support.cuda_runtime import (  # noqa: F401
    cuda_runtime,
    fake_cuda,
    tensor_device,
)
from stable_pretraining.data.pipeline.kernels import image_triton
from stable_pretraining.data.pipeline.ops import _pixel
from stable_pretraining.data.pipeline.ops.randaugment import _OPS
from torchvision.transforms import InterpolationMode

pytestmark = pytest.mark.unit
from stable_pretraining.data.pipeline.ops import _UnmarkedCallable
from stable_pretraining.data.loader import PlanLoader
from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import DatasetInfo, Features, Image, Value
from stable_datasets.storage import RowStorage
from stable_datasets.storage.rows import write_lance_cache
import os
import subprocess
import sys

pytest.importorskip("torchvision")


tvF = pytest.importorskip("torchvision.transforms.v2.functional")
v2 = pytest.importorskip("torchvision.transforms.v2")


H, W, N = 24, 20, 6
SHAPES = np.full((N, 2), (H, W))
MODES = {"bilinear": InterpolationMode.BILINEAR, "nearest": InterpolationMode.NEAREST}


def images(dtype, n=N, c=3, seed=0, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    if dtype == torch.uint8:
        xs = torch.randint(0, 256, (n, c, H, W), dtype=torch.uint8, generator=g)
    else:
        xs = torch.rand((n, c, H, W), generator=g)
    return xs.to(device)


def drawn(op, seed=1, n=N):
    return op.draw(np.random.default_rng(seed), np.full((n, 2), (H, W)))


def close(a, b, *, dtype, frac=0.0, float_tol=1e-4):
    """uint8 within one level, float within ``float_tol``; ``frac`` of pixels may disagree (nearest-neighbour ties)."""
    a, b = (
        torch.as_tensor(np.asarray(a)).float(),
        torch.as_tensor(np.asarray(b)).float(),
    )
    tol = 1.01 if dtype == torch.uint8 else float_tol
    assert a.shape == b.shape
    assert (a - b).abs().gt(tol).float().mean().item() <= frac


GENERIC = {
    "rotation": lambda: T.RandomRotation(30),
    "rotation-nearest": lambda: T.RandomRotation(
        (-20, 45), interpolation="nearest", fill=0.5
    ),
    "affine": lambda: T.RandomAffine(
        15, (0.2, 0.1), (0.8, 1.3), (-5, 10, -5, 5), p=0.8
    ),
    "perspective": lambda: T.RandomPerspective(0.5, 0.7, fill=(0.2, 0.4, 0.6)),
    "erasing": lambda: T.RandomErasing(0.7),
    "erasing-channels": lambda: T.RandomErasing(0.7, value=(0.1, 0.5, 0.9)),
    "erasing-random": lambda: T.RandomErasing(0.7, value="random"),
    "invert": lambda: T.RandomInvert(0.6),
    "posterize": lambda: T.RandomPosterize(3, 0.6),
    "equalize": lambda: T.RandomEqualize(0.6),
    "autocontrast": lambda: T.RandomAutocontrast(0.6),
    "sharpness": lambda: T.RandomAdjustSharpness(2.5, 0.6),
    "permutation": lambda: T.RandomChannelPermutation(0.6),
    "permutation-all": lambda: T.RandomChannelPermutation(1.0),
    "randaugment": lambda: T.RandAugment(3, 12),
    "randaugment-nearest": lambda: T.RandAugment(2, 20, interpolation="nearest"),
}
NEAREST_TIES = {"rotation-nearest": 0.03, "randaugment-nearest": 0.03, "affine": 0.0}
DTYPES = [torch.uint8, torch.float32]


@pytest.fixture(params=sorted(GENERIC))
def op(request):
    return request.param, GENERIC[request.param]()


# ---------------------------------------------------------------------------------------------------------------
# One class, three execution paths
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rows", [1, 2, 4])
@pytest.mark.parametrize("dtype", DTYPES)
def test_cache_blocked_cpu_batch_equals_whole_batch(op, dtype, rows, monkeypatch):
    """The CPU path runs ``rows`` images at a time (the last chunk may be short) and gives the very same batch."""
    _, o = op
    xs, params = images(dtype), drawn(o)
    monkeypatch.setattr(type(o), "block_bytes", None, raising=False)
    whole = o.apply_batch_tensor(xs, params)
    monkeypatch.setattr(type(o), "block_bytes", rows * xs[0].numel() * 4, raising=False)
    assert torch.equal(o.apply_batch_tensor(xs, params), whole)


@pytest.mark.parametrize("dtype", DTYPES)
def test_cache_blocked_noise_equals_whole_batch(dtype, monkeypatch):
    o = T.GaussianNoise((0.05, 0.2), p=0.7, mean=0.1, clip=True, time_axis=None)
    xs, params = images(dtype), drawn(o)
    monkeypatch.setattr(T.GaussianNoise, "block_bytes", None)
    whole = o.apply_batch_tensor(xs, params)
    monkeypatch.setattr(T.GaussianNoise, "block_bytes", 4 * xs[0].numel() * 4)
    assert torch.equal(o.apply_batch_tensor(xs, params), whole)


@pytest.mark.parametrize("dtype", DTYPES)
def test_single_sample_equals_batched(op, dtype, tensor_device):  # noqa: F811
    _, o = op
    xs, params = images(dtype, device=tensor_device), drawn(o)
    batched = o.apply_batch_tensor(xs, params)
    single = torch.stack([o.apply(xs[i], params, i) for i in range(N)])
    assert (
        batched.dtype == xs.dtype
        and batched.shape == xs.shape
        and batched.device == xs.device
    )
    if tensor_device != "cpu":
        close(batched.cpu(), single.cpu(), dtype=dtype, frac=0.01, float_tol=1e-3)
    elif dtype == torch.uint8:
        assert torch.equal(batched, single)
    else:
        torch.testing.assert_close(batched, single, atol=1e-6, rtol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_batch_on_the_device_matches_the_cpu_batch(op, dtype, tensor_device):  # noqa: F811
    """The CPU run is the reference, so on the CPU this only pins determinism; on a GPU it is the parity check."""
    _, o = op
    params = drawn(o)
    want = o.apply_batch_tensor(images(dtype), params)
    got = o.apply_batch_tensor(images(dtype, device=tensor_device), params)
    assert got.device.type == tensor_device and got.dtype == want.dtype
    close(got.cpu(), want, dtype=dtype, frac=0.01, float_tol=1e-3)


@pytest.mark.parametrize("dtype", DTYPES)
def test_output_keeps_dtype_and_unit_range(op, dtype, tensor_device):  # noqa: F811
    name, o = op
    out = o.apply_batch_tensor(images(dtype, device=tensor_device), drawn(o))
    assert out.dtype == dtype
    if dtype == torch.float32 and name != "erasing-random":
        assert out.min() >= -1e-6 and out.max() <= 1 + 1e-6


@pytest.mark.parametrize("dtype", DTYPES)
def test_jax_matches_torch(op, dtype):
    jnp = pytest.importorskip("jax.numpy")
    name, o = op
    xs, params = images(dtype), drawn(o)
    want = o.apply_batch_tensor(xs, params)
    got = o.apply_batch_jax(jnp.asarray(xs.numpy()), params)
    assert got.dtype == jnp.asarray(xs.numpy()).dtype
    close(got, want, dtype=dtype, frac=NEAREST_TIES.get(name, 0.0))


def test_apply_batch_dispatches_on_the_array_type(op):
    jnp = pytest.importorskip("jax.numpy")
    _, o = op
    xs, params = images(torch.uint8), drawn(o)
    assert isinstance(
        o.apply_batch_tensor(jnp.asarray(xs.numpy()), params), type(jnp.asarray(0))
    )
    if not isinstance(o, T.Solarize):
        with pytest.raises(TypeError):
            o.apply(np.zeros((3, H, W), np.uint8), params, 0)


def test_the_same_seed_draws_the_same_parameters_and_pixels(op):
    _, o = op
    xs = images(torch.uint8)
    a, b = drawn(o, seed=5), drawn(o, seed=5)
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    assert torch.equal(o.apply_batch_tensor(xs, a), o.apply_batch_tensor(xs, b))


@pytest.mark.parametrize("dtype", DTYPES)
def test_probability_zero_is_identity_and_one_applies_everywhere(dtype, tensor_device):  # noqa: F811
    xs = images(dtype, device=tensor_device)
    for cls, args in [
        (T.RandomRotation, (30,)),
        (T.RandomAffine, (30,)),
        (T.RandomPerspective, (0.5,)),
        (T.RandomErasing, ()),
        (T.RandomInvert, ()),
        (T.RandomPosterize, (2,)),
        (T.RandomEqualize, ()),
        (T.RandomAutocontrast, ()),
        (T.RandomAdjustSharpness, (3.0,)),
        (T.RandomChannelPermutation, ()),
    ]:
        off, on = cls(*args, p=0.0), cls(*args, p=1.0)
        assert torch.equal(off.apply_batch_tensor(xs, drawn(off)), xs), cls.__name__
        assert not torch.equal(on.apply_batch_tensor(xs, drawn(on)), xs), cls.__name__


def test_unselected_rows_are_returned_bit_exact(tensor_device):  # noqa: F811
    xs = images(torch.uint8, device=tensor_device)
    o = T.RandomPosterize(2, 0.5)
    params = drawn(o)
    out = o.apply_batch_tensor(xs, params)
    assert params["on"].any() and not params["on"].all()
    off = ~torch.as_tensor(params["on"]).to(tensor_device)
    assert torch.equal(out[off], xs[off])


@pytest.mark.parametrize("channels", [1, 3])
def test_grayscale_and_rgb_images_work(channels, tensor_device):  # noqa: F811
    xs = images(torch.uint8, c=channels, device=tensor_device)
    for name, make in GENERIC.items():
        o = make()
        if channels == 1 and len(getattr(o, "_channel_values", lambda: ())()) > 1:
            with pytest.raises(ValueError, match="per-channel values"):
                o.apply_batch_tensor(xs, drawn(o))
        else:
            assert o.apply_batch_tensor(xs, drawn(o)).shape == xs.shape, name


def test_source_target_routing_and_params_are_recorded():
    img = images(torch.uint8, n=4)
    batch = {"image": img, "label": torch.arange(4)}
    pipe = T.Compose(
        T.RandomRotation(20, target="rotated"),
        T.RandomInvert(p=1.0, source="rotated"),
        record_params=True,
    )
    out = pipe.apply_batch(batch, rng=np.random.default_rng(3))
    assert torch.equal(out["image"], img) and out["rotated"].shape == img.shape
    assert not torch.equal(out["rotated"], img) and torch.equal(
        out["label"], batch["label"]
    )
    assert "_params" in out


# ---------------------------------------------------------------------------------------------------------------
# Agreement with torchvision.transforms.v2.functional on the parameters the op drew
# ---------------------------------------------------------------------------------------------------------------
def _fill(fill, dtype):
    scale = 255.0 if dtype == torch.uint8 else 1.0
    return [float(f) * scale for f in fill]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
def test_rotation_matches_torchvision(dtype, mode):
    o = T.RandomRotation(40, interpolation=mode, fill=(0.3, 0.6, 0.9))
    xs, params = images(dtype), drawn(o)
    out = o.apply_batch_tensor(xs, params)
    for i in range(N):
        ref = tvF.rotate(
            xs[i],
            float(params["angle"][i]),
            MODES[mode],
            fill=_fill(o.fill * 3, dtype)[:3],
        )
        close(out[i], ref, dtype=dtype, frac=0.03 if mode == "nearest" else 0.0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
def test_affine_matches_torchvision(dtype, mode):
    o = T.RandomAffine(25, (0.2, 0.2), (0.7, 1.4), (-15, 10, -8, 8), interpolation=mode)
    xs, params = images(dtype), drawn(o)
    out = o.apply_batch_tensor(xs, params)
    for i in range(N):
        ref = tvF.affine(
            xs[i],
            float(params["angle"][i]),
            [int(t) for t in params["translate"][i]],
            float(params["scale"][i]),
            [float(s) for s in params["shear"][i]],
            MODES[mode],
            fill=[0.0] * 3,
        )
        close(out[i], ref, dtype=dtype, frac=0.03 if mode == "nearest" else 0.0)


@pytest.mark.parametrize("device", REAL_CUDA)
@pytest.mark.parametrize("batch", [1, 7])
@pytest.mark.parametrize("fill", [0.0, 0.4, (0.1, 0.5, 0.9)])
@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
@pytest.mark.parametrize(
    "dtype", [torch.uint8, torch.float16, torch.bfloat16, torch.float32]
)
def test_triton_warp_matches_the_grid_sample_warp(dtype, mode, fill, batch, device):
    """Verify Triton warp matches eager ``affine_grid`` + ``grid_sample`` on GPU.

    CPU interpreter checks for the same warp live in
    ``stable_pretraining/tests/unit/kernels/_image_triton_checks.py``.
    """
    x = triton_checks.warp_input(dtype, (batch, 3, 37, 53), device)
    for o in (
        T.RandomRotation(40, interpolation=mode, fill=fill),
        T.RandomAffine(
            25, (0.2, 0.2), (0.7, 1.4), (-15, 10, -8, 8), interpolation=mode, fill=fill
        ),
        T.RandomPerspective(0.6, 1.0, interpolation=mode, fill=fill),
    ):
        triton_checks.check_warp_case(x, o, frac=0.02 if mode == "nearest" else 0.0)


@pytest.mark.parametrize(
    "dtype", [torch.uint8, torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("projective", [False, True])
def test_warp_is_one_triton_launch_for_the_pixel_dtypes_and_grid_sample_otherwise(
    dtype, projective, monkeypatch
):
    pytest.importorskip("triton")
    calls = []
    monkeypatch.setattr(
        image_triton, "warp", lambda x, *args: calls.append((x, *args)) or x
    )
    xs, matrix = (
        images(torch.uint8).to(dtype),
        np.tile(np.eye(3, dtype=np.float32), (N, 1, 1)),
    )
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    _pixel.warp(xs, matrix, "nearest", (0.2, 0.4, 0.6), projective=projective)
    assert not calls, "the CPU takes grid_sample unless Triton's interpreter is on"
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    _pixel.warp(xs, matrix, "nearest", (0.2, 0.4, 0.6), projective=projective)
    assert len(calls) == (dtype != torch.float64)
    if calls:
        x, m, fill, nearest, proj = calls[0]
        assert x is xs and m.dtype == torch.float32 and tuple(m.shape) == (N, 3, 3)
        assert (
            fill.dtype == torch.float32
            and fill.tolist() == pytest.approx([0.2, 0.4, 0.6])
            and nearest
            and proj == projective
        )


@pytest.fixture
def spy_warp(monkeypatch):
    """Triton's interpreter on, and the kernel wrapper replaced by one that records its calls."""
    pytest.importorskip("triton")
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    calls = []
    monkeypatch.setattr(image_triton, "warp", lambda x, *args: calls.append(x) or x)
    return calls


def test_warp_stays_on_grid_sample_where_it_must_be_differentiable(spy_warp):
    matrix = torch.eye(3).repeat(N, 1, 1)
    xs = images(torch.float32).requires_grad_()
    out = _pixel.warp(xs, matrix, "bilinear")
    out.sum().backward()
    assert not spy_warp and out.requires_grad and xs.grad is not None
    with torch.no_grad():
        _pixel.warp(xs, matrix, "bilinear")
    assert spy_warp == [xs]


@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
def test_warp_compiles_with_fullgraph_through_grid_sample(spy_warp, mode, monkeypatch):
    xs, matrix = images(torch.float32), drawn(T.RandomAffine(30, (0.2, 0.2)))["matrix"]
    matrix = torch.as_tensor(matrix)
    compiled = torch.compile(
        lambda x, m: _pixel.warp(x, m, mode, (0.5,), None),
        backend="eager",
        fullgraph=True,
    )
    got = compiled(xs, matrix)
    assert not spy_warp
    monkeypatch.delenv("TRITON_INTERPRET")
    torch.testing.assert_close(got, _pixel.warp(xs, matrix, mode, (0.5,), None))


@pytest.mark.parametrize("device", REAL_CUDA)
def test_triton_warp_takes_more_images_than_the_cuda_grid_has_rows(device):
    """``gridDim.y`` stops at 65535: the batch must not sit on it."""
    x = torch.randint(0, 256, (70000, 1, 8, 8), dtype=torch.uint8, device=device)
    o = T.RandomRotation(30)
    params = o.draw(np.random.default_rng(0), np.full((len(x), 2), (8, 8)))
    got = o.apply_batch_tensor(x, params)
    with triton_checks.torch_only():
        want = o.apply_batch_tensor(x, params)
    assert ((got.int() - want.int()).abs() > 1).float().mean() < 1e-3


@pytest.mark.parametrize("dtype", DTYPES)
def test_perspective_matches_torchvision(dtype):
    o = T.RandomPerspective(0.6, 1.0)
    xs, params = images(dtype), drawn(o)
    out = o.apply_batch_tensor(xs, params)
    start = [[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]
    for i in range(N):
        end = params["endpoints"][i].reshape(4, 2).tolist()
        ref = tvF.perspective(
            xs[i], start, end, InterpolationMode.BILINEAR, fill=[0.0] * 3
        )
        close(out[i], ref, dtype=dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("value", [0.0, 0.25, (0.1, 0.5, 0.9)])
def test_erasing_matches_torchvision(dtype, value):
    o = T.RandomErasing(1.0, value=value)
    xs, params = images(dtype), drawn(o)
    out = o.apply_batch_tensor(xs, params)
    scale = 255.0 if dtype == torch.uint8 else 1.0
    fill = torch.tensor(value if isinstance(value, tuple) else [value] * 3) * scale
    for i in range(N):
        top, left, h, w = (int(v) for v in params["box"][i])
        assert h > 0 and w > 0
        ref = tvF.erase(
            xs[i],
            top,
            left,
            h,
            w,
            fill.round().to(xs.dtype)[:, None, None]
            if dtype == torch.uint8
            else fill.reshape(3, 1, 1),
        )
        close(out[i], ref, dtype=dtype)


def test_erasing_box_respects_scale_and_ratio_and_random_value_varies():
    o = T.RandomErasing(1.0, scale=(0.1, 0.2), ratio=(0.5, 2.0), value="random")
    params = o.draw(np.random.default_rng(0), np.full((400, 2), (64, 48)))
    top, left, h, w = params["box"].T
    hit = h > 0
    assert hit.mean() > 0.9
    assert ((top + h)[hit] <= 64).all() and ((left + w)[hit] <= 48).all()
    area = (h * w)[hit] / (64 * 48)
    assert area.min() >= 0.1 - 1e-2 and area.max() <= 0.2 + 1e-2
    xs = torch.zeros(2, 3, 64, 48)
    out = o.apply_batch_tensor(
        xs, o.draw(np.random.default_rng(0), np.full((2, 2), (64, 48)))
    )
    assert out.std() > 0.1


@pytest.mark.parametrize("dtype", DTYPES)
def test_pixel_ops_match_torchvision(dtype):
    xs = images(dtype)
    cases = [
        (T.RandomPosterize(3, 1.0), lambda x: tvF.posterize(x, 3)),
        (T.RandomEqualize(1.0), tvF.equalize),
        (T.RandomAutocontrast(1.0), tvF.autocontrast),
        (T.RandomAdjustSharpness(2.5, 1.0), lambda x: tvF.adjust_sharpness(x, 2.5)),
        (T.RandomInvert(1.0), tvF.invert),
    ]
    for o, ref in cases:
        close(
            o.apply_batch_tensor(xs, drawn(o)),
            torch.stack([ref(x) for x in xs]),
            dtype=dtype,
        )


def test_posterize_keeps_the_top_bits_on_uint8():
    xs = images(torch.uint8)
    out = T.RandomPosterize(3, 1.0).apply_batch_tensor(
        xs, drawn(T.RandomPosterize(3, 1.0))
    )
    assert torch.equal(out, xs & 0b11100000)


def test_invert_is_solarize_with_a_zero_threshold():
    assert issubclass(T.RandomInvert, T.Solarize)
    xs = images(torch.uint8)
    out = T.RandomInvert(1.0).apply_batch_tensor(xs, drawn(T.RandomInvert(1.0)))
    assert torch.equal(out, 255 - xs)


def test_equalize_and_autocontrast_handle_constant_images():
    flat = torch.full((2, 3, H, W), 77, dtype=torch.uint8)
    for o in (T.RandomEqualize(1.0), T.RandomAutocontrast(1.0)):
        assert torch.equal(o.apply_batch_tensor(flat, drawn(o, n=2)), flat)


def test_channel_permutation_permutes_whole_channels_and_is_deterministic():
    xs = images(torch.uint8)
    o = T.RandomChannelPermutation(1.0)
    params = drawn(o)
    out = o.apply_batch_tensor(xs, params)
    for i in range(N):
        assert sorted(tuple(c.flatten().tolist()) for c in out[i]) == sorted(
            tuple(c.flatten().tolist()) for c in xs[i]
        )
    seen = {
        tuple(
            np.argmax(
                [
                    [torch.equal(out[i][a], xs[i][b]) for b in range(3)]
                    for a in range(3)
                ],
                axis=1,
            )
        )
        for i in range(N)
    }
    assert len(seen) > 1


def test_channel_permutation_is_the_argsort_of_the_stateless_hash_of_each_seed():
    from stable_pretraining.data.pipeline.timeseries import _stateless_uniform

    xs, o = images(torch.float32, c=5), T.RandomChannelPermutation(0.7)
    params = drawn(o)
    out = o.apply_batch_tensor(xs, params)
    order = _stateless_uniform(
        (N, 5), torch.as_tensor(params["seed"]), device="cpu", dtype=torch.float32
    ).argsort(1)
    order[~torch.as_tensor(params["on"])] = torch.arange(5)
    assert torch.equal(out, xs[torch.arange(N)[:, None], order])
    assert not params["on"].all() and params["on"].any()


# ---------------------------------------------------------------------------------------------------------------
# GaussianNoise on images
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", DTYPES)
def test_image_gaussian_noise_statistics_and_clip(dtype):
    xs = torch.full((4, 3, 64, 64), 0.5 if dtype == torch.float32 else 128, dtype=dtype)
    o = T.GaussianNoise(0.1, mean=0.05, time_axis=None)
    out = o.apply_batch_tensor(xs, drawn(o, n=4))
    assert out.dtype == torch.float32
    base = 0.5 if dtype == torch.float32 else 128 / 255
    assert out.mean().item() == pytest.approx(base + 0.05, abs=5e-3)
    assert out.std().item() == pytest.approx(0.1, abs=5e-3)
    clipped = T.GaussianNoise(0.5, time_axis=None, clip=True)
    c = clipped.apply_batch_tensor(xs, drawn(clipped, n=4))
    assert c.min() >= 0 and c.max() <= 1


@pytest.mark.parametrize("dtype", DTYPES)
def test_image_gaussian_noise_single_batched_and_jax_agree(dtype):
    o = T.GaussianNoise(0.2, mean=0.1, time_axis=None, clip=True, p=0.7)
    xs, params = images(dtype), drawn(o)
    batched = o.apply_batch_tensor(xs, params)
    torch.testing.assert_close(
        torch.stack([o.apply(xs[i], params, i) for i in range(N)]),
        batched,
        atol=1e-6,
        rtol=0,
    )
    jnp = pytest.importorskip("jax.numpy")
    close(
        o.apply_batch_jax(jnp.asarray(xs.numpy()), params), batched, dtype=torch.float32
    )


def test_image_gaussian_noise_reads_the_image_key_and_works_on_volumes():
    o = T.GaussianNoise(0.1, time_axis=None)
    assert o.default_source == "image" and not o.fusable_1d
    vol = torch.zeros(2, 1, 8, 8, 8)
    assert o.apply_batch_tensor(vol, drawn(o, n=2)).std() > 0.05
    one_d = T.GaussianNoise(0.1)
    assert one_d.default_source == "series" and one_d.fusable_1d


def test_only_the_plain_series_noise_takes_the_1d_fused_kernel():
    assert "ts1d.window_norm_aug" in str(T.Compose(T.GaussianNoise(0.1)).explain())
    for noise in (
        T.GaussianNoise(0.1, mean=0.5),
        T.GaussianNoise(0.1, clip=True),
        T.GaussianNoise(0.1, time_axis=None),
    ):
        report = str(T.Compose(noise).explain())
        assert "ts1d" not in report and "trailing_eager" in report


def test_series_gaussian_noise_mean_and_clip():
    series = torch.zeros(4, 2000)
    shifted = T.GaussianNoise(0.1, mean=1.0)
    out = shifted.apply_batch_tensor(
        series, shifted.draw(np.random.default_rng(0), np.full((4, 1), 2000))
    )
    assert out.mean().item() == pytest.approx(1.0, abs=0.01)
    clipped = T.GaussianNoise(1.0, clip=True)
    out = clipped.apply_batch_tensor(
        series, clipped.draw(np.random.default_rng(0), np.full((4, 1), 2000))
    )
    assert out.min() >= 0 and out.max() <= 1 and out.max() == 1


# ---------------------------------------------------------------------------------------------------------------
# RandAugment
# ---------------------------------------------------------------------------------------------------------------
class _Forced:
    """A generator stand-in whose ``integers`` draw picks the op index and the sign (its low bit)."""

    def __init__(self, op_index: int, sign: int):
        self.pick = 2 * op_index + int(sign < 0)

    def integers(self, low, high, size):
        return np.full(size, self.pick)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
@pytest.mark.parametrize("magnitude", [0, 9, 30])
def test_every_randaugment_op_matches_torchvision(dtype, mode, magnitude):
    o = T.RandAugment(1, magnitude, 31, interpolation=mode)
    ref = v2.RandAugment(1, magnitude, 31, interpolation=MODES[mode], fill=0)
    xs = images(dtype, n=2)
    shapes = np.full((2, 2), (H, W))
    for k, name in enumerate(_OPS):
        space_fn, signed = ref._AUGMENTATION_SPACE[name]
        mags = space_fn(31, H, W)
        for sign in (1, -1) if signed else (1,):
            out = o.apply_batch_tensor(xs, o.draw(_Forced(k, sign), shapes))
            value = (
                0.0
                if mags is None
                else float(mags[magnitude]) * (sign if signed else 1)
            )
            for i in range(2):
                want = ref._apply_image_or_video_transform(
                    xs[i], name, value, MODES[mode], fill=ref._fill
                )
                close(
                    out[i], want, dtype=dtype, frac=0.03 if mode == "nearest" else 0.0
                )


def test_randaugment_space_and_signature():
    assert _OPS == (
        "Identity", "ShearX", "ShearY", "TranslateX", "TranslateY", "Rotate",
        "Brightness", "Color", "Contrast", "Sharpness", "Posterize", "Solarize", "AutoContrast", "Equalize",
    )  # fmt: skip
    o = T.RandAugment()
    assert (o.num_ops, o.magnitude, o.num_magnitude_bins) == (2, 9, 31)
    params = drawn(o, n=400)
    assert set(np.unique(params["op"])) == set(range(14))
    assert 0.4 < (params["sign"] < 0).mean() < 0.6


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
def test_randaugment_equals_applying_each_drawn_op_to_each_image_in_turn(dtype, mode):
    """Sorting the batch by op, one warp for all geometric ops and the final un-sort change nothing per image."""
    from stable_pretraining.data.pipeline.ops.randaugment import _GEOMETRIC

    o = T.RandAugment(3, 12, interpolation=mode)
    xs, params = images(dtype, n=60), drawn(o, n=60)
    out = o.apply_batch_tensor(xs, params)
    for i in range(len(xs)):
        x = xs[i : i + 1]
        for r in range(o.num_ops):
            name = _OPS[params["op"][i, r]]
            if name in _GEOMETRIC:
                x = _pixel.warp(x, params["matrix"][i : i + 1, r], mode, o.fill, None)
            elif name != "Identity":
                f = np.array(
                    [1.0 + params["sign"][i, r] * o._strength("Brightness", None)],
                    np.float32,
                )
                x = o._apply(_pixel, x, name, _pixel.rows(f, x))
        assert torch.equal(out[i : i + 1], x), (i, params["op"][i])


def test_randaugment_applies_each_round_to_only_the_images_that_drew_it():
    xs = images(torch.uint8, n=400)
    o = T.RandAugment(2, 9)
    params = drawn(o, n=400)
    identity = (params["op"] == 0).all(axis=1)
    out = o.apply_batch_tensor(xs, params)
    assert identity.any()
    assert torch.equal(out[torch.as_tensor(identity)], xs[torch.as_tensor(identity)])


@pytest.mark.parametrize(
    "bad",
    [
        lambda: T.RandAugment(0),
        lambda: T.RandAugment(2, 31),
        lambda: T.RandAugment(2, -1),
        lambda: T.RandAugment(interpolation="bicubic"),
    ],
)
def test_randaugment_validates_its_arguments(bad):
    with pytest.raises(ValueError):
        bad()


# ---------------------------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad",
    [
        lambda: T.RandomRotation(30, interpolation="bicubic"),
        lambda: T.RandomRotation(30, p=1.5),
        lambda: T.RandomRotation(30, fill=2.0),
        lambda: T.RandomRotation((10, -10)),
        lambda: T.RandomAffine(10, translate=(1.5, 0.0)),
        lambda: T.RandomAffine(10, scale=(0.0, 1.0)),
        lambda: T.RandomAffine(10, shear=(1, 2, 3)),
        lambda: T.RandomPerspective(1.5),
        lambda: T.RandomPerspective(0.5, p=-0.1),
        lambda: T.RandomErasing(scale=(0.5, 0.1)),
        lambda: T.RandomErasing(ratio=(2.0, 1.0)),
        lambda: T.RandomErasing(value=2.0),
        lambda: T.RandomPosterize(-1),
        lambda: T.RandomPosterize(9),
        lambda: T.RandomAdjustSharpness(-1.0),
        lambda: T.RandomEqualize(p=2.0),
        lambda: T.RandomChannelPermutation(p=-1.0),
    ],
)
def test_invalid_arguments_raise(bad):
    with pytest.raises((ValueError, TypeError)):
        bad()


def test_batch_input_must_be_four_dimensional_with_the_pixel_dtype():
    o = T.RandomPosterize(3, 1.0)
    with pytest.raises(TypeError, match="uint8 or floating-point"):
        o.apply_batch_tensor(torch.zeros(2, 3, H, W, dtype=torch.int32), drawn(o, n=2))
    with pytest.raises(ValueError, match=r"\(B, C, H, W\)"):
        o.apply_batch_tensor(torch.zeros(3, H, W, dtype=torch.uint8), drawn(o, n=3))


LEVELS = torch.arange(256, dtype=torch.uint8)
THRESHOLDS = [0.0, 1 / 255, 0.25, 0.5, 100 / 255, 128 / 255, 200 / 255, 254 / 255, 1.0]


def _solarize_levels(dtype):
    x = LEVELS.repeat(3, 1).reshape(3, 16, 16)
    return x if dtype == torch.uint8 else x.to(dtype) / 255


@pytest.mark.parametrize("threshold", THRESHOLDS)
def test_uint8_and_float_inputs_invert_the_same_pixels(threshold):
    op = T.Solarize(threshold, p=1.0)
    params = op.draw(np.random.default_rng(0), np.array([[16, 16]]))
    u8 = op.apply(_solarize_levels(torch.uint8), params, 0)
    fl = op.apply(_solarize_levels(torch.float32), params, 0)
    assert u8.dtype == torch.uint8 and fl.dtype == torch.float32
    assert torch.equal((fl * 255).round().to(torch.uint8), u8)
    assert (u8 != _solarize_levels(torch.uint8)).any()


@pytest.mark.parametrize("threshold", THRESHOLDS)
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
def test_batched_matches_per_sample(threshold, dtype):
    op = T.Solarize(threshold, p=0.6)
    params = op.draw(np.random.default_rng(3), np.full((6, 2), 16))
    xs = torch.stack([_solarize_levels(dtype)] * 6)
    got = op.apply_batch_tensor(xs, params)
    want = torch.stack([op.apply(xs[i], params, i) for i in range(6)])
    assert torch.equal(got, want)


def test_a_uint8_level_is_threshold_over_255_on_every_dtype():
    op = T.Solarize(128 / 255, p=1.0)
    params = op.draw(np.random.default_rng(0), np.array([[16, 16]]))
    out = op.apply(_solarize_levels(torch.uint8), params, 0)
    flipped = LEVELS.repeat(3, 1).reshape(3, 16, 16)
    assert torch.equal(out, torch.where(flipped >= 128, 255 - flipped, flipped))


@pytest.mark.parametrize("threshold", [-0.1, 1.5, 128, 128.0, float("nan")])
def test_a_threshold_outside_the_unit_range_is_an_error(threshold):
    with pytest.raises(ValueError, match="fraction of the full range"):
        T.Solarize(threshold)


@pytest.mark.parametrize("threshold", [0.5, 128 / 255, 200 / 255])
@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_jax_matches_the_reference_on_uint8_and_float(threshold, layout):
    pytest.importorskip("jax")
    from stable_pretraining.data.pipeline.kernels.jax import to_jax_array
    from stable_pretraining.data.pipeline.kernels.jax.img2d import run_trailing_ops_jax

    op = T.Solarize(threshold, p=0.7)
    params = op.draw(np.random.default_rng(1), np.full((5, 2), 16))
    for dtype in (torch.uint8, torch.float32):
        xs = torch.stack([_solarize_levels(dtype)] * 5)
        want = op.apply_batch_tensor(xs, params)
        arr = xs if layout == "NCHW" else xs.permute(0, 2, 3, 1)
        got = np.asarray(
            run_trailing_ops_jax(
                [op], [params], to_jax_array(arr.contiguous()), layout=layout
            )
        )
        if layout == "NHWC":
            got = got.transpose(0, 3, 1, 2)
        assert got.dtype == want.numpy().dtype
        np.testing.assert_array_equal(got, want.numpy())


def _normalize_levels(dtype):
    x = torch.arange(256, dtype=torch.uint8).repeat(3, 1).reshape(3, 16, 16)
    return x if dtype == torch.uint8 else x.to(dtype)


def _apply(op, x):
    params = op.draw(np.random.default_rng(0), np.array([x.shape[-2:]]))
    return op.apply(x, params, 0)


def test_uint8_is_scaled_to_the_unit_range_before_normalizing():
    out = _apply(T.Normalize(mean=0.5, std=0.5), _normalize_levels(torch.uint8))
    assert out.dtype == torch.float32 and out.min() == -1.0 and out.max() == 1.0


def test_uint8_and_its_float_scaling_normalize_identically():
    op = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    u8 = _apply(op, _normalize_levels(torch.uint8))
    fl = _apply(op, _normalize_levels(torch.float32) / 255)
    torch.testing.assert_close(u8, fl, atol=1e-6, rtol=0)


def test_float_and_other_integer_dtypes_are_not_rescaled():
    op = T.Normalize(mean=10.0, std=2.0)
    for dtype in (torch.float32, torch.int16, torch.int32):
        torch.testing.assert_close(
            _apply(op, _normalize_levels(dtype)),
            (_normalize_levels(torch.float32) - 10.0) / 2.0,
        )


def test_batched_matches_per_sample_normalize_uint8():
    op = T.Normalize(mean=(0.5, 0.4, 0.3), std=(0.2, 0.3, 0.4))
    params = op.draw(np.random.default_rng(0), np.full((4, 2), 16))
    xs = torch.stack([_normalize_levels(torch.uint8)] * 4)
    want = torch.stack([op.apply(xs[i], params, i) for i in range(4)])
    torch.testing.assert_close(op.apply_batch_tensor(xs, params), want)


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_jax_trailing_matches_the_reference(layout):
    pytest.importorskip("jax")
    from stable_pretraining.data.pipeline.kernels.jax import to_jax_array
    from stable_pretraining.data.pipeline.kernels.jax.img2d import run_trailing_ops_jax

    op = T.Normalize(mean=(0.5, 0.4, 0.3), std=(0.2, 0.3, 0.4))
    params = op.draw(np.random.default_rng(0), np.full((3, 2), 16))
    xs = torch.stack([_normalize_levels(torch.uint8)] * 3)
    want = op.apply_batch_tensor(xs, params).numpy()
    arr = xs if layout == "NCHW" else xs.permute(0, 2, 3, 1)
    got = np.asarray(
        run_trailing_ops_jax(
            [op], [params], to_jax_array(arr.contiguous()), layout=layout
        )
    )
    if layout == "NHWC":
        got = got.transpose(0, 3, 1, 2)
    np.testing.assert_allclose(got, want, atol=1e-5)


SHAPES = [(480, 640), (640, 480), (300, 300), (100, 333), (333, 100), (257, 1023)]


def _image(h, w, dtype=torch.float32):
    x = torch.rand(3, h, w)
    return x if dtype == torch.float32 else (x * 255).to(dtype)


def _shorter_edge(size, h, w):
    """Torchvision's rule: the shorter edge becomes ``size``, the longer is ``int(size * long / short)``."""
    return (size, int(size * w / h)) if h <= w else (int(size * h / w), size)


@pytest.mark.parametrize("mode", ["bilinear", "nearest", "bicubic"])
@pytest.mark.parametrize(("h", "w"), SHAPES)
def test_an_int_size_sets_the_shorter_edge(h, w, mode):
    op = T.Resize(64, interpolation=mode)
    out = T.Compose(op)({"image": _image(h, w)})["image"]
    assert tuple(out.shape[-2:]) == _shorter_edge(64, h, w)


def test_a_tuple_size_is_exact_and_a_one_element_tuple_is_an_int():
    assert tuple(T.Resize((40, 90))({"image": _image(480, 640)})["image"].shape) == (
        3,
        40,
        90,
    )
    assert T.Resize((64,)) == T.Resize(64)
    assert tuple(T.Resize([64])({"image": _image(100, 300)})["image"].shape[-2:]) == (
        64,
        192,
    )


@pytest.mark.parametrize("size", [0, -4, (0, 4), (4, -1), (1, 2, 3)])
def test_a_bad_size_is_an_error(size):
    with pytest.raises(ValueError, match="Resize size"):
        T.Resize(size)


def test_out_shape_matches_what_apply_produces_per_sample():
    op = T.Resize(48)
    shapes = np.array(SHAPES)
    planned = op.out_shape({}, shapes)
    for (h, w), want in zip(SHAPES, planned):
        assert tuple(op.apply(_image(h, w), {}, 0).shape[-2:]) == tuple(want)


def test_a_batch_of_one_shape_is_resized_at_once_and_matches_per_sample():
    xs = torch.rand(4, 3, 120, 200)
    op = T.Resize(32)
    out = T.Compose(op).apply_batch({"image": xs}, rng=np.random.default_rng(0))[
        "image"
    ]
    assert tuple(out.shape) == (4, 3, 32, 53)
    for i in range(4):
        torch.testing.assert_close(out[i], op.apply(xs[i], {}, i))


def test_a_batch_of_mixed_aspect_ratios_returns_a_list_of_exact_outputs():
    items = [_image(h, w) for h, w in SHAPES]
    out = T.Compose(T.Resize(32)).apply_batch(
        {"image": items}, rng=np.random.default_rng(0)
    )["image"]
    assert isinstance(out, list)
    assert [tuple(t.shape[-2:]) for t in out] == [
        _shorter_edge(32, h, w) for h, w in SHAPES
    ]


def test_a_video_clip_keeps_its_frames_and_resizes_each_to_the_shorter_edge():
    clip = torch.rand(5, 3, 90, 160)
    out = T.Compose(T.Resize(45, source="video"))({"video": clip})["video"]
    assert tuple(out.shape) == (5, 3, 45, 80)


def test_an_image_and_its_mask_resize_to_the_same_shape():
    tf = T.Compose(
        T.Resize(
            32,
            source=["image", "mask"],
            interpolation={"image": "bilinear", "mask": "nearest"},
        )
    )
    sample = {
        "image": _image(100, 300),
        "mask": torch.randint(0, 3, (1, 100, 300), dtype=torch.uint8),
    }
    out = tf(sample)
    assert out["image"].shape[-2:] == out["mask"].shape[-2:] == (32, 96)
    assert out["mask"].dtype == torch.uint8


def test_the_signature_tells_a_shorter_edge_from_a_square():
    assert T.Resize(32).signature() != T.Resize((32, 32)).signature()


# ---------------------------------------------------------------------------
# Fused paired spatial path
# ---------------------------------------------------------------------------


def test_compiled_and_reference_pipelines_agree_on_a_shorter_edge_resize():
    tf = T.Compose(T.Resize(24), T.Normalize())
    xs = torch.randint(0, 256, (3, 3, 60, 90), dtype=torch.uint8)
    ref = tf.apply_batch({"image": xs}, rng=np.random.default_rng(0))["image"]
    one = torch.stack([tf({"image": xs[i]})["image"] for i in range(3)])
    assert tuple(ref.shape) == (3, 3, 24, 36)
    torch.testing.assert_close(ref, one, rtol=0, atol=1e-5)


def test_the_dct_downscale_follows_the_shorter_edge():
    from stable_pretraining.data.pipeline.dct import select_dct_scales

    scales = select_dct_scales(
        T.Compose(T.Resize(100)), [{}], np.array([[800, 1600], [200, 4000], [450, 450]])
    )
    assert scales.tolist() == [8, 2, 4]


def test_dct_denominators_follow_crops_choices_and_opaque_ops():
    from stable_pretraining.data.pipeline.dct import select_dct_scales

    shapes = np.array([[256.0, 256.0], [64.0, 64.0]])
    assert select_dct_scales(None, None, shapes).tolist() == [1, 1]
    compiled = T.compile_pipeline(T.Resize((32, 32)))
    inner = compiled.transform
    compiled_params = [{}] if isinstance(inner, T.Compose) else {}
    assert select_dct_scales(compiled, compiled_params, shapes).tolist() == [8, 2]
    crop = select_dct_scales(
        T.RandomResizedCrop((16, 16)),
        {"box": np.array([[0, 0, 128, 128], [0, 0, 16, 16]], np.float64)},
        shapes,
    )
    assert crop.tolist() == [8, 1]
    views = select_dct_scales(
        T.MultiView([T.Resize((32, 32)), T.Resize((64, 64))]),
        {"branches": [[{}], [{}]]},
        shapes,
    )
    assert views.tolist() == [4, 1]
    applied = select_dct_scales(
        T.RandomApply(T.Resize((32, 32)), p=1),
        {"apply": np.array([True, False]), "inner": {}},
        shapes,
    )
    assert applied.tolist() == [8, 1]
    chosen = select_dct_scales(
        T.RandomChoice([T.Resize((32, 32)), T.Resize((128, 128))]),
        {"choice": np.array([0, 1]), "inner": [{}, {}]},
        shapes,
    )
    assert chosen.tolist() == [8, 1]
    flipped = select_dct_scales(
        T.Compose(T.Flip(p=0), T.Resize((32, 32))), [{}, {}], shapes
    )
    assert flipped.tolist() == [8, 2]
    blocked = select_dct_scales(
        T.Compose(T.RandomCrop((16, 16)), T.Resize((8, 8))), [{}, {}], shapes
    )
    assert blocked.tolist() == [1, 1]


RNG = np.random.default_rng(0)


def _hwc(h=6, w=8, c=3):
    return RNG.integers(0, 256, size=(h, w, c), dtype=np.uint8)


def _run(op, x):
    return T.Compose(op)({"image": x}, rng=np.random.default_rng(0))["image"]


# ---------------------------------------------------------------------------
# ToImage
# ---------------------------------------------------------------------------


def test_a_pil_image_becomes_a_float_chw_tensor_in_the_unit_range():
    pil = pytest.importorskip("PIL.Image")
    arr = _hwc()
    out = _run(T.ToImage(), pil.fromarray(arr))
    assert out.dtype == torch.float32 and tuple(out.shape) == (3, 6, 8)
    torch.testing.assert_close(
        out, torch.from_numpy(arr).permute(2, 0, 1).float() / 255
    )


def test_hwc_and_hw_arrays_gain_a_channel_first_layout():
    arr = _hwc(c=4)
    assert tuple(_run(T.ToImage(), arr).shape) == (4, 6, 8)
    assert tuple(_run(T.ToImage(), arr[:, :, 0]).shape) == (1, 6, 8)


def test_uint8_tensors_are_scaled_and_float_tensors_only_cast():
    u8 = torch.arange(256, dtype=torch.uint8).repeat(3, 1).reshape(3, 16, 16)
    out = _run(T.ToImage(), u8)
    assert out.dtype == torch.float32 and out.min() == 0 and out.max() == 1
    f64 = torch.rand(3, 4, 4, dtype=torch.float64)
    got = _run(T.ToImage(), f64)
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, f64.float())


def test_other_dtypes_are_an_error_rather_than_a_guess():
    with pytest.raises(TypeError, match="uint8 or floating-point"):
        _run(T.ToImage(), torch.zeros(3, 4, 4, dtype=torch.int16))


def test_a_batched_tensor_is_converted_at_once_and_matches_per_sample():
    xs = torch.randint(0, 256, (5, 3, 6, 8), dtype=torch.uint8)
    out = T.Compose(T.ToImage()).apply_batch(
        {"image": xs}, rng=np.random.default_rng(0)
    )["image"]
    assert out.dtype == torch.float32 and out.shape == xs.shape
    for i in range(5):
        torch.testing.assert_close(out[i], _run(T.ToImage(), xs[i]))


def test_a_ragged_batch_of_arrays_stays_a_list_of_tensors():
    items = [_hwc(6, 8), _hwc(10, 4), _hwc(6, 8)]
    out = T.Compose(T.ToImage()).apply_batch(
        {"image": items}, rng=np.random.default_rng(0)
    )["image"]
    assert [tuple(t.shape) for t in out] == [(3, 6, 8), (3, 10, 4), (3, 6, 8)]


def test_to_image_then_normalize_gives_the_usual_standardized_tensor():
    arr = _hwc()
    out = _run(T.Compose(T.ToImage(), T.Normalize(mean=0.5, std=0.5)), arr)
    torch.testing.assert_close(
        out, (torch.from_numpy(arr).permute(2, 0, 1).float() / 255 - 0.5) / 0.5
    )


# ---------------------------------------------------------------------------
# RGB
# ---------------------------------------------------------------------------


def test_rgb_repeats_gray_drops_alpha_and_passes_rgb_through():
    gray, rgb, rgba = torch.rand(1, 5, 7), torch.rand(3, 5, 7), torch.rand(4, 5, 7)
    assert torch.equal(_run(T.RGB(), gray), gray.expand(3, 5, 7))
    assert _run(T.RGB(), rgb) is rgb
    assert torch.equal(_run(T.RGB(), rgba), rgba[:3])
    with pytest.raises(ValueError, match="1, 3 or 4 channels"):
        _run(T.RGB(), torch.rand(2, 5, 7))


def test_rgb_converts_a_pil_image_and_keeps_it_a_pil_image():
    pil = pytest.importorskip("PIL.Image")
    out = _run(T.RGB(), pil.fromarray(_hwc(c=4), "RGBA"))
    assert out.mode == "RGB" and out.size == (8, 6)
    assert _run(T.RGB(), pil.fromarray(_hwc(c=1)[:, :, 0], "L")).mode == "RGB"


def test_rgb_on_video_and_batches_acts_on_the_channel_axis():
    video = torch.rand(4, 1, 5, 7)
    assert tuple(_run(T.RGB(), video).shape) == (4, 3, 5, 7)
    batch = torch.rand(2, 4, 5, 7)
    out = T.Compose(T.RGB()).apply_batch(
        {"image": batch}, rng=np.random.default_rng(0)
    )["image"]
    assert torch.equal(out, batch[:, :3])


def test_mixed_channel_batches_of_a_list_are_converted_per_sample():
    items = [torch.rand(1, 5, 7), torch.rand(4, 5, 7), torch.rand(3, 9, 7)]
    out = T.Compose(T.RGB()).apply_batch(
        {"image": items}, rng=np.random.default_rng(0)
    )["image"]
    assert [tuple(t.shape) for t in out] == [(3, 5, 7), (3, 5, 7), (3, 9, 7)]


def test_rgb_then_to_image_on_pil_inputs_is_a_standard_decode_pipeline():
    pil = pytest.importorskip("PIL.Image")
    arr = _hwc(c=4)
    out = _run(T.Compose(T.RGB(), T.ToImage()), pil.fromarray(arr, "RGBA"))
    torch.testing.assert_close(
        out, torch.from_numpy(arr[:, :, :3]).permute(2, 0, 1).float() / 255
    )


# ---------------------------------------------------------------------------
# JAX
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_jax_trailing_matches_the_reference_convert(layout):
    pytest.importorskip("jax")
    from stable_pretraining.data.pipeline.kernels.jax import to_jax_array
    from stable_pretraining.data.pipeline.kernels.jax.img2d import run_trailing_ops_jax

    for op, channels in ((T.ToImage(), 3), (T.RGB(), 1), (T.RGB(), 4)):
        xs = torch.randint(0, 256, (3, channels, 6, 8), dtype=torch.uint8)
        want = op.apply_batch_tensor(xs, {}).numpy()
        arr = xs if layout == "NCHW" else xs.permute(0, 2, 3, 1)
        got = np.asarray(
            run_trailing_ops_jax(
                [op], [{}], to_jax_array(arr.contiguous()), layout=layout
            )
        )
        if layout == "NHWC":
            got = got.transpose(0, 3, 1, 2)
        assert got.dtype == want.dtype
        np.testing.assert_allclose(got, want, atol=1e-6)


# ---------------------------------------------------------------------------
# External library ops
# ---------------------------------------------------------------------------


@pytest.fixture(params=["v1", "v2"])
def tv(request):
    pytest.importorskip("torchvision")
    if request.param == "v1":
        import torchvision.transforms as tvt
    else:
        import torchvision.transforms.v2 as tvt
    return tvt


def _lowered(fn):
    (op,) = T.Compose(fn).ops
    return op


def test_torchvision_ops_stay_external_callables(tv):
    op = _lowered(tv.ToTensor() if hasattr(tv, "ToTensor") else tv.ToImage())
    assert isinstance(op, _UnmarkedCallable) and op.external
    if tv.__name__.endswith("v2"):
        import torchvision.transforms.v2 as v2
        from torchvision import tv_tensors

        for fn in (
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.ToDtype({tv_tensors.Image: torch.float32, "others": None}, scale=True),
            v2.RGB(),
            v2.ToDtype(torch.float32),
            v2.ToDtype(torch.uint8, scale=True),
            v2.ToDtype(torch.float16, scale=True),
        ):
            ext = _lowered(fn)
            assert isinstance(ext, _UnmarkedCallable) and ext.external


def test_native_pipeline_matches_torchvision_functional_decode():
    pytest.importorskip("torchvision")
    pil = pytest.importorskip("PIL.Image")
    import torchvision.transforms.v2 as v2

    ext = v2.Compose(
        [
            v2.RGB(),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize([0.5] * 3, [0.25] * 3),
        ]
    )
    image = pil.fromarray(_hwc(c=4), "RGBA")
    got = T.Compose(
        T.RGB(),
        T.ToImage(),
        T.Normalize([0.5] * 3, [0.25] * 3),
    )({"image": image}, rng=np.random.default_rng(0))["image"]
    torch.testing.assert_close(got, ext(image), rtol=0, atol=1e-6)


def _image_ds(tmp_path, n=12, size=48):
    rng = np.random.default_rng(10)
    features = Features(
        {
            "image": Image(encode_format="PNG"),
            "label": Value("int64"),
            "id": Value("int64"),
        }
    )
    rows = [
        {
            "image": rng.integers(0, 256, (size, size, 3), dtype=np.uint8),
            "label": i % 3,
            "id": i,
        }
        for i in range(n)
    ]
    cache_dir = tmp_path / "cache"
    meta = write_lance_cache(enumerate(rows), features, cache_dir, num_encode_workers=0)
    opened = open_cache(meta.cache_dir, features)
    return StableDataset(
        features=features,
        info=DatasetInfo(features=features),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=RowStorage(),
    )


def _load(ds, tf, **kw):
    return list(
        PlanLoader.from_dataset(
            ds, 4, transforms=tf, shuffle=True, seed=7, warn_fusion_breaks=False, **kw
        )
    )


def _close(a, b, *, atol, frac=0.0):
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    assert a.shape == b.shape and (np.abs(a - b) > atol).mean() <= frac


def test_to_image_after_the_crop_stays_fused(tmp_path):
    tf = T.Compose(T.RandomResizedCrop(24), T.ToImage(), T.Normalize())
    text = str(tf.explain())
    assert "view=view_frames" in text and "trailing" not in text
    ds = _image_ds(tmp_path, n=12)
    fast, ref = _load(ds, tf, workers=0), _load(ds, tf, reference=True)
    for a, b in zip(fast, ref):
        _close(a["image"], b["image"], atol=2e-4)


def test_to_image_after_the_crop_stays_fused_for_sparse_patches(tmp_path):
    tf = T.Compose(
        T.RandomResizedCrop(24),
        T.ToImage(),
        T.Normalize(),
        T.PatchMask(8, keep_ratio=0.5, mask_target="keep_idx"),
    )
    assert "view=view_patches" in str(tf.explain())
    ds = _image_ds(tmp_path, n=12)
    fast, ref = _load(ds, tf, workers=0), _load(ds, tf, reference=True)
    assert len(fast) == len(ref) == 3
    for a, b in zip(fast, ref):
        assert torch.equal(a["keep_idx"], b["keep_idx"])
        _close(a["image"], b["image"], atol=2e-4)


def test_to_image_after_the_crop_matches_the_reference_on_cuda(tmp_path, cuda_runtime):  # noqa: F811
    tf = T.Compose(T.RandomResizedCrop(24), T.ToImage(), T.Normalize())
    ds = _image_ds(tmp_path, n=12)
    staged, ref = (
        _load(ds, tf, device="cuda", workers=0, pin_memory=False),
        _load(ds, tf, reference=True),
    )
    assert len(staged) == len(ref) == 3
    for a, b in zip(staged, ref):
        _close(
            a["image"].cpu(),
            b["image"],
            atol=2e-4,
            frac=0.0 if cuda_runtime == "fake" else 0.001,
        )


def test_to_image_after_the_crop_matches_the_reference_for_sparse_patches_on_cuda(
    tmp_path, cuda_runtime
):  # noqa: F811
    tf = T.Compose(
        T.RandomResizedCrop(24),
        T.ToImage(),
        T.Normalize(),
        T.PatchMask(8, keep_ratio=0.5, mask_target="keep_idx"),
    )
    ds = _image_ds(tmp_path, n=12)
    staged, ref = (
        _load(ds, tf, device="cuda", workers=0, pin_memory=False),
        _load(ds, tf, reference=True),
    )
    assert len(staged) == len(ref) == 3
    for a, b in zip(staged, ref):
        assert torch.equal(a["keep_idx"].cpu(), b["keep_idx"])
        _close(
            a["image"].cpu(),
            b["image"],
            atol=2e-4,
            frac=0.0 if cuda_runtime == "fake" else 0.001,
        )


def test_to_image_with_flip_and_color_jitter_still_plans_one_fused_view():
    tf = T.Compose(
        T.RandomResizedCrop(24),
        T.ToImage(),
        T.Flip(),
        T.ToImage(),
        T.ColorJitter(0.2, 0.2, 0.2),
        T.Normalize(),
    )
    assert "trailing" not in str(tf.explain())


def test_an_op_after_to_image_still_trails_the_fused_view():
    tf = T.Compose(
        T.RandomResizedCrop(24), T.ToImage(), T.RandomRotation(10), T.Normalize()
    )
    assert "view=view_frames + trailing" in str(tf.explain())


def test_the_kernels_agree_with_torch_in_the_triton_interpreter():
    pytest.importorskip("triton")
    code = "from stable_pretraining.tests.unit.kernels import _image_triton_checks as c; c.run_all('cpu')"
    p = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0, p.stdout + p.stderr


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_kernels_agree_with_torch_on_cuda():
    from stable_pretraining.tests.unit.kernels import _image_triton_checks as checks

    checks.run_all("cuda")


def test_the_kernels_take_only_what_triton_runs(monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    assert not image_triton.usable(torch.zeros(2, 3))
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    assert image_triton.usable(torch.zeros(2, 3)) and image_triton.usable(
        torch.zeros(2, 3, dtype=torch.uint8)
    )
    assert not image_triton.usable(torch.zeros(2, 3, dtype=torch.float16))
    assert image_triton.usable(torch.zeros(2, 3, dtype=torch.bfloat16), ("bfloat16",))
