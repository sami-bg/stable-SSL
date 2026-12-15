"""Fused pipeline contracts that do not need a dataset package: opaque ops, storage specs, temporal pushdown."""

from __future__ import annotations

import warnings

import numpy as np
import pytest


pytestmark = pytest.mark.unit

torch = pytest.importorskip("torch")

from stable_pretraining.data.pipeline import (  # noqa: E402
    Compose,
    Flip,
    FusionBreakWarning,
    MultiView,
    PatchMask,
    RandomApply,
    RandomResizedCrop,
    Resize,
    compile_pipeline,
)
from stable_pretraining.data.pipeline.ops import _UnmarkedCallable  # noqa: E402
from stable_pretraining.data.pipeline.ops.temporal import (  # noqa: E402
    UniformTemporalSubsample,
    bind_plan_temporal_keep,
    frame_positions,
)


class _Keep:
    def __init__(self, window, index):
        self.temporal_window = window
        self.temporal_index = index


def _external():
    cls = type("Resize", (), {"__call__": lambda self, x: x})
    cls.__module__ = "torchvision.transforms.v2"
    return cls()


def test_compile_pipeline_resizes_the_shorter_edge():
    image = torch.arange(3 * 16 * 20, dtype=torch.float32).reshape(1, 3, 16, 20)
    compiled = compile_pipeline(Compose(Resize(8)))
    out = compiled.apply_batch({"image": image})["image"]
    assert tuple(out.shape) == (1, 3, 8, 10)


def test_an_external_op_runs_untouched_and_warns_once():
    ext = _external()
    native_first = Compose(RandomResizedCrop(8), ext)
    (crop, wrapped) = native_first.ops
    assert isinstance(crop, RandomResizedCrop) and isinstance(wrapped, _UnmarkedCallable) and wrapped.fn is ext
    with pytest.warns(FusionBreakWarning) as caught:
        report = native_first.explain()
    assert len(caught) == 1
    assert report.partial_decode is True
    with pytest.warns(FusionBreakWarning) as caught:
        blocked = Compose(ext, RandomResizedCrop(8)).explain()
    assert len(caught) == 1 and blocked.partial_decode is False


def test_several_fusion_breaks_are_one_warning():
    pipe = Compose((lambda x: x), (lambda x: x * 2))
    with pytest.warns(FusionBreakWarning) as caught:
        report = pipe.explain()
    assert len(caught) == 1 and len(report.warnings_emitted) == 2
    with warnings.catch_warnings():
        warnings.simplefilter("error", FusionBreakWarning)
        pipe.explain()
        pipe.compile()


def test_storage_spec_inferred_from_frames_stride_and_opaque_ops():
    video = compile_pipeline(
        Compose(Resize(128, source="video"), Flip(source="video")),
        frames=16,
        stride=1,
        modality="video",
    ).storage_spec_inferred
    assert video.codec == "h264" and video.profile == "baseline"
    assert video.short_edge_px == 128 and video.keyint == 16 and video.fps == 30.0 and video.crf == 23

    sparse = compile_pipeline(
        Compose(Resize(112, source="video"), PatchMask(patch_size=16, keep_ratio=0.25, source="video")),
        frames=16,
        stride=1,
    ).storage_spec_inferred
    assert sparse.codec == "jpeg" and sparse.short_edge_px == 112 and sparse.profile == "baseline"

    stepped = compile_pipeline(Compose(Resize(64, source="video")), frames=16, stride=4).storage_spec_inferred
    assert stepped.codec == "jpeg" and stepped.keyint == 61
    assert stepped.fps == pytest.approx(16 * 30 / 61)

    hidden = compile_pipeline(
        Compose(_external(), Resize(128, source="video"), PatchMask(patch_size=16, keep_ratio=0.25, source="video")),
        frames=16,
        stride=1,
    ).storage_spec_inferred
    assert hidden.codec == "h264" and hidden.short_edge_px is None

    image = compile_pipeline(Compose(Resize(32))).storage_spec_inferred
    assert type(image).__name__ == "ResizedImageStorage" and image.restart_interval == 1


def test_multiview_unions_temporal_indices_and_remaps_them():
    eight = UniformTemporalSubsample(8)
    four = UniformTemporalSubsample(4)
    same = MultiView([Compose(eight), Compose(UniformTemporalSubsample(8))])
    np.testing.assert_array_equal(frame_positions(same, 16), eight.indices(16))

    mixed = MultiView([Compose(four), Compose(eight)])
    union = frame_positions(mixed, 16)
    np.testing.assert_array_equal(union, np.unique(np.concatenate([four.indices(16), eight.indices(16)])))

    assert frame_positions(MultiView([Compose(four), Compose(Flip(source="video"))]), 16) is None
    outer = Compose(eight, MultiView([Compose(Flip(source="video")), Compose(Resize(16, source="video"))]))
    np.testing.assert_array_equal(frame_positions(outer, 16), eight.indices(16))
    assert frame_positions(RandomApply(eight, p=1.0), 16) is not None
    assert frame_positions(RandomApply(eight, p=0.5), 16) is None

    full = np.arange(16)
    decoded = full[union]
    with bind_plan_temporal_keep(_Keep(16, union)):
        got = four.apply(decoded, {}, 0)
    np.testing.assert_array_equal(got, full[four.indices(16)])


def test_cpu_decode_fraction_accepts_a_share_or_auto():
    from stable_pretraining.data.loader.decode_split import check_cpu_decode_fraction

    assert check_cpu_decode_fraction(0) == 0.0
    assert check_cpu_decode_fraction(1) == 1.0
    assert check_cpu_decode_fraction("auto") == "auto"
    with pytest.raises(ValueError, match="cpu_decode_fraction"):
        check_cpu_decode_fraction(2)
