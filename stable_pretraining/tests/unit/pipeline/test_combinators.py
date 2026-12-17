"""Combinator transforms: ``RandomApply`` fold, ``RandomChoice`` / ``RandomApply`` row partitioning, and ``__call__`` rejecting batched dicts."""

from __future__ import annotations

import warnings
import numpy as np
import pytest
pytestmark = pytest.mark.unit
torch = pytest.importorskip('torch')
import stable_pretraining.data.pipeline as T
from stable_pretraining.data.pipeline.kernels import select_view_fast
from stable_pretraining.data.pipeline.node import walk
from stable_pretraining.data.pipeline.random import fold_random_apply
import torch
from stable_pretraining.data.pipeline.node import shapes_from_batch






tv2 = pytest.importorskip("torchvision.transforms.v2")



@pytest.fixture(autouse=True)
def _no_fusion_breaks():
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.FusionBreakWarning)
        yield


def _kinds(node):
    return [type(n).__name__ for n in walk(node)]


def _leaf(node, cls):
    return next(n for n in walk(node) if isinstance(n, cls))


def _view(*extra_tail):
    return T.Compose(
        T.RandomResizedCrop(16, scale=(0.4, 1.0)),
        T.Flip(p=0.5),
        *extra_tail,
        T.Normalize(),
    )


def _dense_ssl(tf):
    sel, _, plan = select_view_fast(tf, device="cpu", modality="img2d")
    assert sel is not None and sel.matched, getattr(sel, "fallback_reason", None)
    assert plan.branches[0].signature[0] == "img2d.dense_ssl"
    return plan


def test_native_random_apply_folds_probability_and_fuses():
    tf = _view(T.RandomApply(T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.5), p=0.8))
    assert "RandomApply" not in _kinds(tf) and _leaf(
        tf, T.ColorJitter
    ).p == pytest.approx(0.4)
    _dense_ssl(tf)


def test_torchvision_ops_are_not_folded_or_fused():
    from stable_pretraining.data.pipeline.ops import _UnmarkedCallable

    tf = T.Compose(
        tv2.RandomResizedCrop(16, scale=(0.4, 1.0)),
        tv2.RandomHorizontalFlip(0.5),
        tv2.RandomApply([tv2.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
        tv2.RandomApply([tv2.GaussianBlur(7, sigma=(0.1, 2.0))], p=0.5),
        tv2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        warn_fusion_breaks=False,
    )
    unmarked = [n for n in walk(tf) if isinstance(n, _UnmarkedCallable)]
    assert len(unmarked) == 5
    sel, _, _ = select_view_fast(tf, device="cpu", modality="img2d")
    assert sel is None or not sel.matched


def test_probability_is_the_product_per_sample():
    folded = fold_random_apply(T.RandomApply(T.Solarize(threshold=0.5, p=0.5), p=0.6))
    rng = np.random.default_rng(0)
    draws = [folded.draw(rng, np.array([[8, 8]]))["solarize"][0] for _ in range(4000)]
    assert abs(float(np.mean(draws)) - 0.3) < 0.03


def test_video_random_apply_folds_into_dense_clips():
    tf = T.Compose(
        T.RandomResizedCrop(16, scale=(0.4, 1.0), source="video"),
        T.RandomApply(T.ColorJitter(0.4, 0.4, 0.2, 0.1, source="video"), p=0.7),
        T.Normalize(source="video"),
    )
    assert "RandomApply" not in _kinds(tf)
    sel, _, plan = select_view_fast(tf, device="cpu", modality="video")
    assert (
        sel is not None
        and sel.matched
        and plan.branches[0].signature[0] == "video.dense_clips"
    )







class Mark(T.Op):
    """Writes ``value + noise[i]`` into the image and records how many rows each batched call saw."""

    default_source = "image"
    modalities = ("image",)
    is_recognized = True

    def __init__(self, value: float, log: list[int]):
        self.value, self.log = value, log
        self.source = self.target = None
        self._validate_keys()

    def draw(self, rng, shapes):
        return {"noise": rng.random(len(shapes))}

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        return (
            torch.zeros_like(x, dtype=torch.float32)
            + self.value
            + float(params["noise"][i])
        )

    def apply_batch_tensor(
        self, xs, params, origins=None, *, key=None, interpolation=None
    ):
        self.log.append(len(xs))
        noise = torch.as_tensor(params["noise"], dtype=torch.float32).view(-1, 1, 1, 1)
        return torch.zeros_like(xs, dtype=torch.float32) + self.value + noise

    def signature(self):
        return ("Mark", self.value)


def _batch(n=12, size=6):
    return {
        "image": torch.randint(0, 256, (n, 3, size, size), dtype=torch.uint8),
        "label": torch.arange(n),
    }


def _reference(tf, batch, seed):
    """Per-sample ``apply`` over parameters drawn exactly as ``apply_batch`` draws them."""
    params = tf.draw(np.random.default_rng(seed), shapes_from_batch(tf, batch))
    rows = [
        tf.apply({k: v[i] for k, v in batch.items()}, params, i)
        for i in range(len(batch["label"]))
    ]
    return params, rows


def _assert_rows_equal(out, rows):
    for i, row in enumerate(rows):
        assert torch.equal(out["image"][i], row["image"]), f"row {i}"
        assert out["label"][i] == row["label"]


@pytest.mark.parametrize("seed", range(4))
def test_each_branch_sees_only_its_rows_and_results_equal_the_per_sample_reference(
    seed,
):
    log: list[list[int]] = [[], [], []]
    tf = T.Compose(
        T.RandomChoice(
            [Mark(10, log[0]), Mark(20, log[1]), Mark(30, log[2])], p=[0.2, 0.5, 0.3]
        )
    )
    batch = _batch()
    out = tf.apply_batch(batch, rng=np.random.default_rng(seed))
    params, rows = _reference(tf, batch, seed)
    counts = np.bincount(params[0]["choice"], minlength=3)
    assert [sum(entries) for entries in log] == counts.tolist()
    assert all(len(entries) <= 1 for entries in log), "one batched call per branch"
    _assert_rows_equal(out, rows)


def test_a_branch_nobody_chose_never_runs():
    log: list[list[int]] = [[], [], []]
    tf = T.Compose(
        T.RandomChoice(
            [Mark(10, log[0]), Mark(20, log[1]), Mark(30, log[2])], p=[1.0, 0.0, 0.0]
        )
    )
    out = tf.apply_batch(_batch(), rng=np.random.default_rng(0))
    assert log == [[12], [], []] and out["image"].shape == (12, 3, 6, 6)


def test_a_batch_of_one_and_the_label_riding_along():
    tf = T.Compose(T.RandomChoice([T.Flip(p=1.0), T.Flip(p=0.0)]))
    batch = _batch(n=1)
    out = tf.apply_batch(batch, rng=np.random.default_rng(0))
    assert out["image"].shape == batch["image"].shape and torch.equal(
        out["label"], batch["label"]
    )


def test_random_apply_runs_its_op_only_on_the_rows_that_apply():
    log: list[int] = []
    tf = T.Compose(T.RandomApply(Mark(10, log), p=0.4))
    batch = _batch(n=40)
    out = tf.apply_batch(batch, rng=np.random.default_rng(3))
    params, rows = _reference(tf, batch, 3)
    applied = params[0]["apply"]
    assert 0 < applied.sum() < 40 and log == [int(applied.sum())]
    _assert_rows_equal(out, rows)
    skipped = ~applied
    assert torch.equal(
        out["image"][torch.as_tensor(skipped)], batch["image"][torch.as_tensor(skipped)]
    )


def test_branches_with_different_output_shapes_come_back_as_exact_rows():
    tf = T.Compose(T.RandomChoice([T.Resize((8, 8)), T.Resize((6, 10))]))
    batch = _batch()
    out = tf.apply_batch(batch, rng=np.random.default_rng(1))
    params, rows = _reference(tf, batch, 1)
    assert isinstance(out["image"], list)
    assert [tuple(t.shape) for t in out["image"]] == [
        tuple(r["image"].shape) for r in rows
    ]
    assert {tuple(t.shape[-2:]) for t in out["image"]} == {(8, 8), (6, 10)}
    for got, want in zip(out["image"], rows):
        assert torch.equal(got, want["image"])


def test_branches_with_different_dtypes_promote_instead_of_truncating():
    tf = T.Compose(T.RandomChoice([T.Flip(p=1.0), T.ToImage()]))
    batch = _batch()
    out = tf.apply_batch(batch, rng=np.random.default_rng(2))
    params, rows = _reference(tf, batch, 2)
    assert out["image"].dtype == torch.float32
    for i, row in enumerate(rows):
        want = row["image"].to(torch.float32)
        assert torch.equal(out["image"][i], want)


def test_the_compiled_pipeline_partitions_the_same_way():
    log: list[list[int]] = [[], []]
    tf = T.Compose(
        T.RandomChoice([Mark(10, log[0]), Mark(20, log[1])]),
        T.Normalize(mean=0.0, std=2.0),
    )
    compiled = tf.compile()
    batch = _batch(n=16)
    out = compiled.apply_batch(
        {k: v.clone() for k, v in batch.items()}, rng=np.random.default_rng(5)
    )
    assert (
        sum(sum(entries) for entries in log) == 16
        and max(len(entries) for entries in log) == 1
    )
    ref = tf.apply_batch(
        {k: v.clone() for k, v in batch.items()}, rng=np.random.default_rng(5)
    )
    assert torch.equal(out["image"], ref["image"])


def test_the_compiled_random_apply_partitions_and_matches_the_reference():
    log: list[int] = []
    tf = T.Compose(T.RandomApply(Mark(10, log), p=0.5), T.Flip(p=0.5))
    compiled = tf.compile()
    batch = _batch(n=24)
    out = compiled.apply_batch(
        {k: v.clone() for k, v in batch.items()}, rng=np.random.default_rng(9)
    )
    ref = tf.apply_batch(
        {k: v.clone() for k, v in batch.items()}, rng=np.random.default_rng(9)
    )
    assert len(log) == 2 and 0 < log[0] < 24 and log[0] == log[1]
    assert torch.equal(out["image"], ref["image"])


def test_nested_choices_and_multiview_branches_slice_their_parameters_too():
    inner = T.RandomChoice([T.Flip(p=1.0), T.Resize((6, 6)), T.Grayscale(p=1.0)])
    tf = T.Compose(
        T.RandomChoice([inner, T.RandomApply(T.Flip(p=1.0), p=0.5)], p=[0.7, 0.3])
    )
    batch = _batch(n=30)
    out = tf.apply_batch(batch, rng=np.random.default_rng(4))
    _, rows = _reference(tf, batch, 4)
    for i, row in enumerate(rows):
        assert torch.equal(
            out["image"][i].to(torch.float32), row["image"].to(torch.float32)
        ), f"row {i}"


def test_a_choice_inside_a_multiview_stays_per_sample_deterministic():
    tf = T.Compose(
        T.MultiView([T.RandomChoice([T.Flip(p=1.0), T.Flip(p=0.0)]), T.Flip(p=0.5)])
    )
    batch = _batch(n=10)
    first = tf.apply_batch(batch, rng=np.random.default_rng(6))
    again = tf.apply_batch(batch, rng=np.random.default_rng(6))
    for a, b in zip(first["views"], again["views"]):
        assert torch.equal(a["image"], b["image"])







def _flip_pipeline(source):
    return T.Compose(T.Flip(p=0.5, source=source))


BATCHES = {
    "image": {"image": torch.rand(4, 3, 8, 8), "label": torch.arange(4)},
    "grayscale-image": {"image": torch.rand(4, 8, 8), "sample_idx": torch.arange(4)},
    "video": {"video": torch.rand(4, 5, 3, 8, 8), "label": torch.arange(4)},
    "volume": {"image": torch.rand(4, 1, 6, 6, 6), "label": torch.arange(4)},
    "series": {"series": torch.rand(4, 2, 32), "label": torch.arange(4)},
    "numpy": {"image": np.random.rand(4, 3, 8, 8), "label": np.arange(4)},
}


@pytest.mark.parametrize("name", BATCHES)
def test_a_collated_batch_is_rejected_with_a_pointer_to_apply_batch(name):
    batch = BATCHES[name]
    source = next(k for k in batch if k not in ("label", "sample_idx"))
    with pytest.raises(ValueError, match=r"apply_batch"):
        _flip_pipeline(source)(batch)
    with pytest.raises(ValueError, match=r"takes one sample"):
        T.Flip(p=0.5, source=source)(batch)


@pytest.mark.parametrize("name", [n for n in BATCHES if n != "numpy"])
def test_apply_batch_takes_the_same_batch(name):
    batch = BATCHES[name]
    source = next(k for k in batch if k not in ("label", "sample_idx"))
    out = _flip_pipeline(source).apply_batch(batch, rng=np.random.default_rng(0))
    assert tuple(out[source].shape) == tuple(batch[source].shape)


def test_single_samples_pass_whatever_their_rank():
    rng = np.random.default_rng(0)
    cases = [
        ("image", torch.rand(3, 8, 8), torch.tensor(2)),
        ("video", torch.rand(4, 3, 8, 8), torch.tensor(1)),
        ("image", torch.rand(1, 6, 6, 6), 3),
        ("series", torch.rand(4, 32), np.int64(0)),
        ("image", torch.rand(8, 8), torch.tensor(1)),
    ]
    for source, x, label in cases:
        out = _flip_pipeline(source)(
            {source: x, "label": label, "sample_idx": 5}, rng=rng
        )
        assert out[source].shape == x.shape


def test_a_batch_of_one_row_is_one_draw_and_passes():
    out = _flip_pipeline("image")(
        {"image": torch.rand(1, 3, 8, 8), "label": torch.tensor([2])}
    )
    assert out["image"].shape == (1, 3, 8, 8)


def test_a_one_dimensional_source_beside_a_per_element_label_is_a_sample():
    tokens = torch.arange(6)
    out = T.Compose(T.Flip(p=0.0, source="tokens", axis=-1))(
        {"tokens": tokens, "label": torch.arange(6)}
    )
    assert torch.equal(out["tokens"], tokens)


def test_a_loader_style_mixed_dict_with_non_row_keys_is_untouched():
    sample = {"image": torch.rand(3, 8, 8), "id": torch.arange(3), "meta": {"a": 1}}
    assert _flip_pipeline("image")(sample)["image"].shape == (3, 8, 8)
