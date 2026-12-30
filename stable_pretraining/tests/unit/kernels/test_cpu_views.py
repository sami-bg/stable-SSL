"""Tests for the numba CPU view-stage image kernels.

Compares ``stable_pretraining.data.pipeline.kernels.views.cpu`` against the
torch ``roi_align`` path on identical drawn parameters within the registry's
``1/255`` view tolerance, plus fast-path selection, fallbacks, and determinism.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import stable_pretraining.data.pipeline as T
from stable_pretraining.data.loader import PlanLoader
from stable_pretraining.tests.unit.loader.test_cuda_stages import _jpeg_planner_with
from stable_pretraining.tests.unit.loader.test_cuda_staging import (
    CHAINS,
    _canvas_and_params,
    _run,
)
from stable_pretraining.data.pipeline.kernels.views import cpu, cpu_roi

pytestmark = pytest.mark.skipif(not cpu.AVAILABLE, reason="needs numba")
torch = pytest.importorskip("torch")
pytest.importorskip("numba")
from stable_pretraining.data.pipeline.kernels.views import cpu_roi


def _tensors(out):
    if isinstance(out, torch.Tensor):
        yield out
    elif isinstance(out, dict):
        for v in out.values():
            yield from _tensors(v)
    elif isinstance(out, (list, tuple)):
        for v in out:
            yield from _tensors(v)


def _view_chain(patch=False, pivot="view"):
    return T.Compose(
        T.RandomResizedCrop(40, scale=(0.25, 0.9)),
        T.Flip(p=0.5),
        T.ColorJitter(0.4, 0.4, 0.4, 0.2, p=1.0, contrast_pivot=pivot),
        T.Grayscale(p=0.3),
        T.Solarize(0.5, p=0.3),
        T.Normalize(),
        *([T.PatchMask(patch_size=8, keep_ratio=0.5)] if patch else []),
    )


EXTRA = {
    "dense": lambda: _view_chain(),
    "sparse": lambda: _view_chain(patch=True),
    "sparse_image_pivot": lambda: _view_chain(patch=True, pivot="image"),
    "multiview_blur": lambda: CHAINS["multiview"](),
    "uint8_level_threshold": lambda: T.Compose(
        T.RandomResizedCrop(40, scale=(0.25, 0.9)),
        T.Solarize(128 / 255, p=1.0),
        T.Normalize(),
    ),
}


@pytest.mark.parametrize("chain", sorted(EXTRA))
def test_cpu_views_match_the_torch_roi_align_path(tmp_path, monkeypatch, chain):
    tf = EXTRA[chain]()
    _, plan, canvas, params, _, view_plan = _canvas_and_params(tmp_path, tf, "1/1")
    calls = []
    for name in ("dense_views", "sparse_views"):
        real = getattr(cpu, name)
        monkeypatch.setattr(
            cpu, name, lambda *a, _real=real, _name=name, **k: (calls.append(_name), _real(*a, **k))[1]
        )  # fmt: skip
    fast = list(_tensors(_run(canvas, view_plan, params, plan)))
    assert calls, "the numba views did not run"
    assert ("sparse_views" in calls) == (
        chain == "sparse"
    )  # the image pivot needs the whole dense view

    monkeypatch.setattr(cpu, "AVAILABLE", False)
    monkeypatch.setattr(
        cpu_roi, "available", lambda: False
    )  # else the reference is cpu_roi, not torchvision
    ref = list(_tensors(_run(canvas, view_plan, params, plan)))
    assert len(fast) == len(ref) and fast
    for a, b in zip(fast, ref):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert float((a - b).abs().max()) <= 1 / 255 + 1e-6


def test_unavailable_numba_falls_back_to_the_torch_path(tmp_path, monkeypatch):
    _, plan, canvas, params, _, view_plan = _canvas_and_params(
        tmp_path, CHAINS["single"](), "1/1"
    )
    monkeypatch.setattr(cpu, "AVAILABLE", False)
    monkeypatch.setattr(cpu_roi, "available", lambda: False)
    monkeypatch.setattr(cpu, "view_dense", None, raising=False)
    out = list(_tensors(_run(canvas, view_plan, params, plan)))
    assert out and all(torch.isfinite(t).all() for t in out)
    assert (
        cpu.gaussian_blur(torch.zeros(1, 3, 8, 8), np.ones(1, np.float32), (3, 3))
        is None
    )


@pytest.mark.parametrize(
    ("size", "kernel"), [((5, 7), 3), ((24, 24), 23), ((9, 40), (5, 9))]
)
def test_gaussian_blur_matches_the_conv2d_reference(size, kernel):
    op = T.GaussianBlur(kernel, sigma=(0.5, 2.0), p=1.0)
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.random((5, 3, *size), dtype=np.float32))
    params = op.draw(rng, np.zeros((5, 2)))
    params["sigma"][2] = 0.0
    got = op.apply_batch_tensor(x, params)
    want = torch.stack([op.apply(x[i], params, i) for i in range(5)])
    torch.testing.assert_close(got, want, atol=1e-5, rtol=0)
    assert torch.equal(got[2], x[2])


def test_loader_outputs_are_identical_for_any_worker_count(tmp_path):
    tf = CHAINS["multiview"]()
    planner, source = _jpeg_planner_with(tmp_path, tf)

    def run(workers):
        loader = PlanLoader(planner, source, batch_size=4, seed=55, workers=workers)
        out = [
            {k: v.clone() for k, v in b.items() if isinstance(v, torch.Tensor)}
            for b in loader
        ]
        loader.close()
        return out

    a, b = run(0), run(2)
    assert len(a) == len(b) > 1
    for x, y in zip(a, b):
        assert x.keys() == y.keys()
        for k in x:
            assert torch.equal(x[k], y[k]), k


_COLD_CACHE_CHILD = """
import sys
import numpy as np
import torch
from stable_pretraining.data.pipeline.kernels.views import cpu

rng = np.random.default_rng(0)
src = torch.from_numpy(rng.integers(0, 256, (4, 40, 56, 3), dtype=np.uint8))
info = {
    "B": 4, "out_h": 24, "out_w": 24, "sr": np.full(4, 2), "flip": np.array([True, False, True, False]),
    "boxes": np.array([[2, 3, 30, 40], [0, 0, 40, 56], [10, 12, 25, 30], [5, 5, 35, 50]], np.float32),
    "jitter": rng.uniform(0.6, 1.4, (4, 4)).astype(np.float32), "hue": None, "has_contrast": True,
    "solarize": None, "sol_thresh": None, "apply_norm": True, "mean": np.array([0.4, 0.5, 0.6], np.float32),
    "std": np.array([0.2, 0.25, 0.3], np.float32), "contrast_pivot": "image", "trailing_ops": [], "trailing_params": [],
}  # fmt: skip
zeros = np.zeros(4, np.int64)
out = cpu.dense_views(src, (zeros, zeros, np.full(4, 40), np.full(4, 56)), True, info)
np.save(sys.argv[1], out.numpy())
"""


def test_a_kernel_loaded_from_the_numba_cache_gives_the_bits_of_the_one_that_compiled_it(
    tmp_path,
):
    """Verify a cached numba kernel produces identical bits to the compiling process.

    Batches must not depend on worker count or whether the kernel was loaded
    from the on-disk numba cache.
    """
    import os
    import subprocess
    import sys

    child = tmp_path / "child.py"
    child.write_text(_COLD_CACHE_CHILD)
    outs = []
    for name in ("compiled", "cached"):
        env = dict(
            os.environ,
            NUMBA_CACHE_DIR=str(tmp_path / "cache"),
            PYTHONPATH=os.pathsep.join(sys.path),
        )
        subprocess.run(
            [sys.executable, str(child), str(tmp_path / f"{name}.npy")],
            check=True,
            env=env,
        )
        outs.append(np.load(tmp_path / f"{name}.npy"))
    assert np.array_equal(outs[0], outs[1])


# ruff: noqa: E402  (the imports follow the importorskip checks)

roi_align = pytest.importorskip("torchvision.ops").roi_align


@pytest.mark.parametrize("sr", [2, 1, 0])
def test_matches_torchvision_roi_align(sr):
    rng = np.random.default_rng(sr)
    n, H, W = 8, 64, 90
    src = rng.integers(0, 256, (n, H, W, 3), dtype=np.uint8)
    geo = np.array([[0, 0, H, W]] * n, np.int64)
    geo[3], geo[5] = (
        [5, 7, 40, 60],
        [0, 0, 33, 41],
    )  # valid sub-regions of a padded canvas
    boxes = np.zeros((n, 4), np.float32)
    for f, (_, _, h, w) in enumerate(geo):
        bh, bw = rng.uniform(5, h), rng.uniform(5, w)
        by, bx = rng.uniform(0, h - bh), rng.uniform(0, w - bw)
        boxes[f] = [by, bx, by + bh, bx + bw]
    boxes[6] = [0, 0, H, W]
    got = cpu_roi.roi_align_u8(src, geo, boxes, np.full(n, sr), (24, 32))
    for f, (y0, x0, h, w) in enumerate(geo):
        frame = (
            torch.from_numpy(src[f, y0 : y0 + h, x0 : x0 + w])
            .permute(2, 0, 1)
            .float()
            .div(255)[None]
        )
        rois = torch.tensor([[0, boxes[f, 1], boxes[f, 0], boxes[f, 3], boxes[f, 2]]])
        want = roi_align(frame, rois, (24, 32), 1.0, sr, aligned=True)[0].numpy()
        np.testing.assert_allclose(got[f], want, atol=1e-5)


def test_dense_view_stage_uses_it_without_changing_the_batch(monkeypatch):
    """The CPU dense view of a uint8 canvas gives torchvision's result whichever kernel runs it."""
    from stable_pretraining.data.pipeline.kernels.views import runners

    rng = np.random.default_rng(0)
    src = torch.from_numpy(rng.integers(0, 256, (3, 4, 40, 56, 3), dtype=np.uint8))
    info = {
        "B": 3, "out_h": 16, "out_w": 16, "sr": np.full(3, 2), "flip": np.array([True, False, True]),
        "boxes": np.array([[2, 3, 30, 40], [0, 0, 40, 56], [10, 12, 25, 30]], np.float32),
        "jitter": None, "hue": None, "has_contrast": False, "solarize": None, "sol_thresh": None,
        "apply_norm": False, "mean": None, "std": None, "contrast_pivot": "image", "trailing_ops": [],
        "trailing_params": [],
    }  # fmt: skip
    zeros = np.zeros(3, np.int64)
    args = (src, zeros, zeros, np.full(3, 40), np.full(3, 56), 4, True, True, info)
    fast = runners._run_dense_cpu_or_torch(*args)
    monkeypatch.setattr(cpu_roi, "available", lambda: False)
    slow = runners._run_dense_cpu_or_torch(*args)
    np.testing.assert_allclose(fast.numpy(), slow.numpy(), atol=1e-5)
