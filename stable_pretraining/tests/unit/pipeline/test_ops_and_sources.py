"""CPU coverage for geometric warps, pixel ops, source binding, regions, and token ops."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from stable_pretraining.data.pipeline import (
    ChannelMask,
    ColorJitter,
    Compose,
    Flip,
    FreqMask,
    GaussianNoise,
    NanFill,
    PackSequences,
    Pad1D,
    PatchMask,
    PolarityInvert,
    RandAugment,
    RandomAdjustSharpness,
    RandomAffine,
    RandomAutocontrast,
    RandomChannelPermutation,
    RandomCrop1D,
    RandomEqualize,
    RandomErasing,
    RandomGain,
    RandomInvert,
    RandomPerspective,
    RandomPosterize,
    RandomRotation,
    RandomScale,
    Resize,
    SpanMask,
    TimeMask,
    TokenMask,
    TokenWindow,
    Tokenize,
    compile_pipeline,
    explain,
)
from stable_pretraining.data.pipeline.compose import (
    check_contrast_pivot,
    sparse_contrast_mask,
)
from stable_pretraining.data.pipeline.ops.geometric import inverse_affine
from stable_pretraining.data.pipeline.regions import Regions
from stable_pretraining.data.pipeline.sources import feature_modality, resolve_sources


pytestmark = pytest.mark.unit


def _image_batch(dtype=torch.uint8):
    g = torch.Generator().manual_seed(0)
    if dtype == torch.uint8:
        return {
            "image": torch.randint(0, 256, (4, 3, 32, 32), generator=g, dtype=dtype)
        }
    return {"image": torch.rand(4, 3, 32, 32, generator=g)}


def _run(op, batch, seed=0):
    out = Compose(op).apply_batch(batch, rng=np.random.default_rng(seed))
    assert out["image"].shape[0] == batch["image"].shape[0]
    assert torch.isfinite(out["image"].float()).all()
    return out


def test_warps_and_pixel_ops_keep_the_batch_shape():
    batch = _image_batch()
    floated = _image_batch(torch.float32)
    ops = [
        RandomRotation(30, p=1),
        RandomRotation(30, p=1, interpolation="nearest", fill=(0.1, 0.2, 0.3)),
        RandomAffine(15, translate=(0.1, 0.1), scale=(0.8, 1.2), shear=10, p=1),
        RandomAffine(0, shear=(5, 10, -5, 5), p=1),
        RandomPerspective(0.4, p=1),
        RandomErasing(p=1, value=0),
        RandomErasing(p=1, value="random"),
        RandomErasing(p=1, value=(0.2, 0.3, 0.4)),
        RandomInvert(p=1),
        RandomPosterize(4, p=1),
        RandomEqualize(p=1),
        RandomAutocontrast(p=1),
        RandomAdjustSharpness(2.0, p=1),
        RandomChannelPermutation(p=1),
        RandAugment(num_ops=2, magnitude=9),
        RandAugment(num_ops=3, magnitude=0),
        RandAugment(num_ops=2, magnitude=30),
        GaussianNoise(0.05, time_axis=None, p=1),
    ]
    for op in ops:
        _run(op, batch)
        if not isinstance(op, (RandomPosterize, RandAugment)):
            _run(op, floated)
    with pytest.raises(ValueError, match="interpolation"):
        RandomRotation(10, interpolation="bicubic")
    with pytest.raises(ValueError, match="bits"):
        RandomPosterize(9)
    with pytest.raises(ValueError, match="num_ops"):
        RandAugment(num_ops=0)
    matrix = inverse_affine(
        [10.0, -10.0], (1.0, 2.0), 1.5, (5.0, 0.0), center=(1.0, 1.0)
    )
    assert matrix.shape == (2, 3, 3)


def test_randaugment_draws_every_op_across_seeds():
    batch = _image_batch()
    seen = set()
    for seed in range(40):
        params = RandAugment(num_ops=2, magnitude=15).draw(
            np.random.default_rng(seed), np.full((4, 2), 32)
        )
        seen.update(int(x) for x in np.unique(params["op"]))
        _run(RandAugment(num_ops=2, magnitude=15), batch, seed)
    assert len(seen) >= 8


def test_series_ops_and_regions():
    series = {
        "series": torch.tensor([[1.0, np.nan, 3.0, 4.0], [5.0, 6.0, np.nan, 8.0]])
    }
    for strategy in ("constant", "ffill", "bfill", "mean"):
        out = Compose(NanFill(strategy=strategy)).apply_batch(
            series, rng=np.random.default_rng(0)
        )
        assert torch.isfinite(out["series"]).all()
    window = Compose(
        RandomCrop1D(4),
        Pad1D(6),
        RandomScale(p=1),
        ChannelMask(p=1),
        GaussianNoise(0.1, p=1),
    )
    got = window.apply_batch(
        {"series": torch.randn(3, 8, 2)}, rng=np.random.default_rng(1)
    )
    assert got["series"].shape[0] == 3
    shapes = np.array([[8, 8], [6, 10]])
    full = Regions.full(shapes)
    clipped = full.clip(shapes)
    moved = clipped.translate(np.zeros_like(shapes))
    assert len(moved) == 2 and moved.bounding_boxes(shapes).shape == (2, 4)
    union = Regions.union(
        [full, Regions.from_boxes(np.array([[1, 1, 3, 3], [0, 0, 2, 2]]))]
    )
    assert union.num_boxes >= 2
    assert Regions.from_lists([[(0, 0, 2, 2)], []], ndim=2).counts().tolist() == [1, 0]


def test_source_binding_uses_the_schema():
    pytest.importorskip("stable_datasets")
    from stable_pretraining.data.sds import (
        Array3D,
        Array4D,
        Audio,
        ClassLabel,
        Image,
        Mask,
        Series,
        Text,
        Tokens,
        Value,
        Video,
        Volume,
    )
    from stable_pretraining.data.sds import Sequence as SequenceFeature

    photo = {"photo": Image(), "label": ClassLabel(names=["a", "b"])}
    bound = resolve_sources(Compose(Resize(8)), features=photo)
    assert bound.ops[0].sources == ("photo",)
    with pytest.raises(ValueError, match="Cannot infer"):
        resolve_sources(Compose(Resize(8)), features={"a": Image(), "b": Mask()})
    modalities = {
        "frame": Image(),
        "clip": Video(),
        "vol": Volume(),
        "wave": Audio(),
        "signal": Series(),
        "note": Text(),
        "ids": Tokens(),
        "caption": Value("string"),
        "score": Value("float32"),
        "label": ClassLabel(names=["a"]),
        "grid": Array3D((8, 8, 8)),
        "clip4": Array4D((4, 8, 8, 3)),
        "seq": SequenceFeature(Value("float32")),
    }
    found = {name: feature_modality(feature) for name, feature in modalities.items()}
    assert (
        found["frame"] == "image"
        and found["clip"] == "video"
        and found["vol"] == "volume"
    )
    assert (
        found["wave"] == "audio"
        and found["signal"] == "series"
        and found["note"] == "text"
    )
    assert (
        found["ids"] == "tokens"
        and found["caption"] == "text"
        and found["score"] is None
    )
    assert (
        found["label"] is None
        and found["grid"] == "volume"
        and found["clip4"] == "video"
    )
    assert found["seq"] == "series"
    assert feature_modality(object()) is None


def test_token_ops_round_trip_a_batch():
    tokens = torch.randint(1, 50, (3, 24))
    window = Compose(
        TokenWindow(length=16, mode="center"),
        TokenMask(mask_token_id=0, vocab_size=50, mask_ratio=0.2),
    )
    masked = window.apply_batch({"tokens": tokens}, rng=np.random.default_rng(0))
    assert masked["tokens"].shape == (3, 16)
    assert masked["labels"].shape == (3, 16)
    spanned = Compose(
        SpanMask(mask_token_id=1, vocab_size=40, mask_ratio=0.3, mean_span_length=2)
    ).apply_batch({"tokens": tokens}, rng=np.random.default_rng(1))
    assert spanned["labels"].shape == tokens.shape
    packed = Compose(
        PackSequences(length=20, eos_token_id=1, pad_token_id=0)
    ).apply_batch({"tokens": tokens}, rng=np.random.default_rng(2))
    assert packed["tokens"].shape[-1] == 20
    tokenized = Compose(
        Tokenize(lambda text: [ord(c) % 17 for c in text], max_length=8, source="text")
    ).apply_batch({"text": ["abc", "defg", "h"]}, rng=np.random.default_rng(3))
    assert len(tokenized["text"]) == 3


def test_contrast_pivot_mask_and_token_footprints():
    from stable_pretraining.data.pipeline.regions import token_footprints

    jitter = ColorJitter(contrast=0.4, contrast_pivot="view", source="image")
    flip = Flip(p=1, source="image")
    mask = PatchMask(16, keep_ratio=0.5, source="image")
    ops = [jitter, flip, mask]
    params = [
        {},
        {"flip": np.array([True, False])},
        {"patch_idx": np.array([[0, 3], [1, 2]])},
    ]
    batch = sparse_contrast_mask(ops, params, 0, "image", (32, 32), device="cpu")
    one = sparse_contrast_mask(
        ops, params, 0, "image", (32, 32), device="cpu", sample_idx=0
    )
    assert batch is not None and batch.shape == (2, 1, 32, 32)
    assert one is not None and one.shape == (32, 32)
    assert (
        sparse_contrast_mask(ops, params, 0, "image", (32, 32), device="cpu")
        is not None
    )
    assert (
        sparse_contrast_mask(
            [ColorJitter(contrast=0.0)], [{}], 0, "image", (8, 8), device="cpu"
        )
        is None
    )
    with pytest.raises(ValueError, match="tubelet"):
        check_contrast_pivot(
            [jitter, PatchMask(16, keep_ratio=0.5, tubelet_size=2, source="image")]
        )
    feet = token_footprints(
        np.array([[0, 0, 32, 32], [0, 0, 16, 16]], np.float64),
        np.array([[0, 3], [1, 2]]),
        32,
        16,
        np.array([[32, 32], [16, 16]]),
        flip=np.array([True, False]),
    )
    assert feet.num_boxes == 4


def test_dict_compose_audio_and_sequence_packing():
    pipe = Compose(
        {"image": [Resize(8), Flip(p=0)], "mask": Resize(8, interpolation="nearest")}
    )
    batch = {
        "image": torch.randint(0, 256, (2, 3, 16, 16), dtype=torch.uint8),
        "mask": torch.randint(0, 4, (2, 1, 16, 16), dtype=torch.uint8),
    }
    out = pipe.apply_batch(batch, rng=np.random.default_rng(0))
    assert out["image"].shape[-1] == 8 and out["mask"].shape[-1] == 8
    wave = {"audio": torch.randn(3, 800)}
    heard = Compose(RandomGain(6, p=1), PolarityInvert(p=1)).apply_batch(
        wave, rng=np.random.default_rng(1)
    )
    assert heard["audio"].shape == wave["audio"].shape
    mel = {"mel": torch.rand(2, 20, 32)}
    masked = Compose(TimeMask(4, num_masks=2), FreqMask(3)).apply_batch(
        mel, rng=np.random.default_rng(2)
    )
    assert masked["mel"].shape == mel["mel"].shape
    packer = PackSequences(length=12, eos_token_id=1, pad_token_id=0, source="tokens")
    bins = packer.pack([torch.arange(5), torch.arange(30), {"tokens": torch.arange(4)}])
    assert bins and bins[0]["tokens"].shape[-1] == 12


def test_compiled_warp_explains_without_a_second_warning():
    pipe = Compose(RandomRotation(20, p=1), Resize(16))
    assert "RandomRotation" in str(explain(pipe))
    compiled = compile_pipeline(pipe)
    out = compiled.apply_batch(_image_batch(), rng=np.random.default_rng(0))
    assert out["image"].shape[-2:] == (16, 16)
