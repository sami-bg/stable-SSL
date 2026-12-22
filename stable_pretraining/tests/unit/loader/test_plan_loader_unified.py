"""Tests for unified PlanLoader.from_dataset(Storage, ) / PlanLoader.from_dataset(StableDataset, ) -> PlanLoader across all modalities."""

from __future__ import annotations

from stable_pretraining.data.loader import PlanLoader
import gc
import tracemalloc
import numpy as np
import pytest
import torch
from stable_datasets.codecs import RestartJpeg
from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import (
    Array3D,
    Audio,
    ClassLabel,
    DatasetInfo,
    Features,
    Image,
    Mask,
    Series,
    Value,
    Video,
    VideoStorage,
)
from stable_pretraining.data.loader import EpochSampler, Planner, Records, Uniform
from stable_datasets.storage import RowStorage, VideoFramesStorage
from stable_datasets.storage.rows import write_lance_cache
from stable_datasets.storage.sources import LocalSource
from stable_pretraining.data.pipeline import (
    ColorJitter,
    Compose,
    Flip,
    MultiView,
    Normalize,
    RandomCrop,
    RandomResizedCrop,
    Resize,
    ZScoreScaler,
)

torch = pytest.importorskip("torch")
pytest.importorskip("numba")
from stable_pretraining.data.loader import Planner, SamplingIndex, build_batch
from stable_pretraining.data.loader._rng import SampleRngs
from stable_pretraining.data.pipeline import (
    Compose,
    Flip,
    MultiView,
    Normalize,
    RandomResizedCrop,
)

pytest.importorskip("torchvision")
from stable_datasets.codecs import Chunks, RestartJpeg
from stable_datasets.codecs.chunks import encode
from stable_pretraining.data.loader import (
    Planner,
    Records,
    SamplingIndex,
    Uniform,
    fetch_and_decode,
)
from stable_pretraining.data.loader.plan import COALESCE_GAP
from stable_pretraining.data.pipeline import (
    Compose,
    Flip,
    Normalize,
    RandomCrop,
    RandomResizedCrop,
)
from stable_pretraining.data.loader import (
    ClassBalanced,
    ClipWindows,
    SamplingIndex,
    Uniform,
    Weighted,
)
import pickle
from stable_pretraining.data.loader import (
    ClassBalanced,
    EpochSampler,
    SamplingIndex,
    Uniform,
    Weighted,
    coerce_sampler,
)


def _make_lance_dataset(
    tmp_path, features: Features, rows: list[dict], *, storage=None
) -> StableDataset:
    cache_dir = tmp_path / "cache"
    if storage is None:
        meta = write_lance_cache(
            enumerate(rows), features, cache_dir, num_encode_workers=0
        )
    else:
        meta = storage.write(enumerate(rows), features, str(cache_dir))
    opened = open_cache(meta.cache_dir, features)
    return StableDataset(
        features=features,
        info=DatasetInfo(features=features),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=storage or RowStorage(),
    )


def _write_avis(root, size, frames, step) -> list[str]:
    cv2 = pytest.importorskip("cv2")
    root.mkdir()
    paths = []
    for v_idx in range(2):
        path = root / f"v{v_idx}.avi"
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (size, size)
        )
        assert writer.isOpened()
        for f in range(frames):
            writer.write(
                np.full(
                    (size, size, 3), (v_idx * step * 6 + f * step) % 256, dtype=np.uint8
                )
            )
        writer.release()
        paths.append(str(path))
    return paths


def test_images_and_labels_multiview_through_lance_loader(tmp_path):
    rng = np.random.default_rng(0)
    features = Features(
        {"image": Image(encode_format="PNG"), "label": ClassLabel(names=["cat", "dog"])}
    )
    rows = [
        {"image": rng.integers(0, 256, (64, 64, 3), dtype=np.uint8), "label": i % 2}
        for i in range(12)
    ]
    ds = _make_lance_dataset(tmp_path, features, rows)

    tf = MultiView(
        {
            "global": Compose(
                RandomResizedCrop(32, scale=(0.4, 1.0)), Flip(), Normalize()
            ),
            "local": Compose(
                RandomResizedCrop(16, scale=(0.1, 0.4)), ColorJitter(), Normalize()
            ),
        }
    )
    loader = PlanLoader.from_dataset(ds, 4, transforms=tf, shuffle=True, seed=7)
    assert (
        isinstance(loader, PlanLoader)
        and len(loader) == 3
        and loader.compiled_pipeline is not None
    )

    batches = list(loader)
    assert len(batches) == 3
    for b in batches:
        assert b["global"]["image"].shape == (4, 3, 32, 32)
        assert b["local"]["image"].shape == (4, 3, 16, 16)
        assert set(b) == {"global", "local"}
        assert b["global"]["label"].shape == b["local"]["label"].shape == (4,)


def test_paired_image_mask_metadata_and_reference_equivalence(tmp_path):
    rng = np.random.default_rng(1)
    features = Features(
        {
            "image": Image(encode_format="PNG"),
            "mask": Mask(dtype="uint8"),
            "label": Value("int64"),
            "tag": Value("string"),
        }
    )
    rows = [
        {
            "image": rng.integers(0, 256, (48, 48, 3), dtype=np.uint8),
            "mask": rng.integers(0, 5, (48, 48), dtype=np.uint8),
            "label": i,
            "tag": f"sample_{i}",
        }
        for i in range(10)
    ]
    ds = _make_lance_dataset(tmp_path, features, rows)

    tf = Compose(
        RandomResizedCrop(
            24,
            scale=(0.4, 1.0),
            source=["image", "mask"],
            interpolation={"image": "bilinear", "mask": "nearest"},
        ),
        Flip(p=0.5, source=["image", "mask"]),
        Normalize(source="image"),
    )
    fast_loader = PlanLoader.from_dataset(
        ds, 4, transforms=tf, shuffle=True, seed=13, reference=False
    )
    ref_loader = PlanLoader.from_dataset(
        ds, 4, transforms=tf, shuffle=True, seed=13, reference=True
    )
    assert (
        fast_loader.compiled_pipeline is not None
        and ref_loader.compiled_pipeline is None
    )

    fast_batches = list(fast_loader)
    ref_batches = list(ref_loader)
    assert len(fast_batches) == len(ref_batches) == 3
    for fb, rb in zip(fast_batches, ref_batches):
        assert fb["mask"].dtype == torch.uint8
        assert set(fb["mask"].unique().tolist()).issubset({0, 1, 2, 3, 4})
        assert torch.allclose(fb["image"], rb["image"], atol=1e-4)
        assert torch.equal(fb["mask"], rb["mask"])
        assert torch.equal(fb["label"], rb["label"])
        assert fb["tag"] == rb["tag"]


def test_audio_and_timeseries_ragged_1d_padding_and_lengths(tmp_path):
    rng = np.random.default_rng(2)
    features = Features(
        {
            "audio": Audio(sample_rate=16000),
            "series": Series(dtype="float32"),
            "meta": Value("string"),
            "label": Value("int64"),
        }
    )
    audio_lens = [100, 250, 175, 80, 300]
    series_lens = [10, 22, 15, 7, 19]
    rows = [
        {
            "audio": {
                "array": rng.standard_normal(al).astype(np.float32),
                "sample_rate": 16000,
            },
            "series": rng.standard_normal((sl, 4)).astype(np.float32),
            "meta": f"clip_{i}",
            "label": i,
        }
        for i, (al, sl) in enumerate(zip(audio_lens, series_lens))
    ]
    ds = _make_lance_dataset(tmp_path, features, rows)

    loader = PlanLoader.from_dataset(ds, 3, shuffle=False, pad_value=-1.0)
    batches = list(loader)
    assert len(batches) == 2

    b0 = batches[0]
    assert b0["audio"].shape == (3, 250)
    assert b0["audio_lengths"].tolist() == [100, 250, 175]
    assert b0["audio_sample_rate"].tolist() == [16000, 16000, 16000]
    assert torch.all(b0["audio"][0, 100:] == -1.0)
    assert torch.all(b0["audio"][2, 175:] == -1.0)

    assert b0["series"].shape == (3, 22, 4)
    assert b0["series_lengths"].tolist() == [10, 22, 15]
    assert torch.all(b0["series"][0, 10:] == -1.0)
    assert b0["meta"] == ["clip_0", "clip_1", "clip_2"]
    assert b0["label"].tolist() == [0, 1, 2]

    scaler = ZScoreScaler(source="series").fit(
        np.concatenate([r["series"] for r in rows], axis=0)
    )
    scaled_b0 = next(
        iter(PlanLoader.from_dataset(ds, 3, transforms=scaler, shuffle=False))
    )
    assert scaled_b0["series"].shape == (3, 22, 4)
    assert scaled_b0["series_lengths"].tolist() == [10, 22, 15]


def test_3d_volume_modality_through_plan_loader(tmp_path):
    rng = np.random.default_rng(3)
    features = Features(
        {
            "volume": Array3D(shape=(12, 12, 12), dtype="float32"),
            "label": Value("int64"),
        }
    )
    rows = [
        {"volume": rng.standard_normal((12, 12, 12)).astype(np.float32), "label": i}
        for i in range(6)
    ]
    ds = _make_lance_dataset(tmp_path, features, rows)

    tf = RandomCrop((8, 8, 8), source="volume")
    loader = PlanLoader.from_dataset(ds, 3, transforms=tf, shuffle=False, seed=4)
    batch = next(iter(loader))
    assert batch["volume"].shape == (3, 8, 8, 8)
    assert batch["label"].tolist() == [0, 1, 2]


def test_video_frames_storage_loader_yields_clip_tensors(tmp_path):
    video_paths = _write_avis(tmp_path / "videos", 32, 8, 10)
    features = Features(
        {
            "video": Video(storage="frames", allowed_extensions=(".avi", ".mp4")),
            "label": Value("int64"),
        }
    )
    rows = [{"video": p, "label": i} for i, p in enumerate(video_paths)]
    ds = _make_lance_dataset(tmp_path, features, rows, storage=VideoFramesStorage())

    tf = Compose(Resize(16, source="video"), Flip(p=0.5, source="video"))
    loader = PlanLoader.from_dataset(
        ds, 4, frames=4, stride=1, transforms=tf, shuffle=False, seed=0
    )
    assert isinstance(loader, PlanLoader)
    batch = next(iter(loader))
    assert (
        batch["video"].shape == (4, 4, 3, 16, 16)
        and batch["video"].dtype == torch.float32
    )
    assert batch["label"].shape == (4,)


def test_video_store_storage_loader_yields_clip_tensors(tmp_path):
    import shutil

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg required to build VideoStorage cache")
    pytest.importorskip("torchcodec")
    video_paths = _write_avis(tmp_path / "videos_mp4", 64, 10, 15)
    vs = VideoStorage(codec="jpeg", quality=85)
    features = Features(
        {
            "video": Video(
                storage="jpeg", allowed_extensions=(".avi", ".mp4"), settings=vs
            ),
            "label": Value("int64"),
        }
    )
    rows = [{"video": p, "label": i} for i, p in enumerate(video_paths)]
    ds = _make_lance_dataset(tmp_path, features, rows, storage=vs)

    loader = PlanLoader.from_dataset(
        ds,
        2,
        frames=4,
        stride=1,
        transforms=Resize(32, source="video"),
        shuffle=False,
        seed=0,
    )
    batch = next(iter(loader))
    assert batch["video"].shape == (2, 4, 3, 32, 32)
    assert sorted(batch["label"].tolist()) == [0, 1]


@pytest.mark.parametrize("world_size", [1, 4])
def test_ddp_exact_once_per_epoch_through_dataset_loader(tmp_path, world_size):
    features = Features({"id": Value("int64"), "x": Value("float32")})
    n = 37
    rows = [{"id": i, "x": float(i)} for i in range(n)]
    ds = _make_lance_dataset(tmp_path, features, rows)

    ep0_order = []
    for epoch in (0, 1):
        seen = []
        for rank in range(world_size):
            loader = PlanLoader.from_dataset(
                ds, 5, shuffle=True, seed=21, rank=rank, world_size=world_size
            )
            loader.set_epoch(epoch)
            rank_ids = []
            for batch in loader:
                rank_ids.extend(batch["id"].tolist())
            assert len(rank_ids) == loader.sampler.shard_size(n)
            seen.extend(rank_ids)
        assert len(seen) == n
        assert set(seen) == set(range(n))
        if epoch == 0:
            ep0_order = seen
        else:
            assert seen != ep0_order


def test_worker_count_invariance_dataset_loader_workers_0_vs_4(tmp_path):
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
            "image": rng.integers(0, 256, (48, 48, 3), dtype=np.uint8),
            "label": i % 3,
            "id": i,
        }
        for i in range(25)
    ]
    ds = _make_lance_dataset(tmp_path, features, rows)

    tf = Compose(
        RandomResizedCrop(24, scale=(0.3, 1.0)),
        Flip(p=0.5),
        ColorJitter(0.2, 0.2, 0.2, p=0.8),
        Normalize(),
    )
    b0 = list(
        PlanLoader.from_dataset(ds, 4, transforms=tf, shuffle=True, seed=99, workers=0)
    )
    b4 = list(
        PlanLoader.from_dataset(ds, 4, transforms=tf, shuffle=True, seed=99, workers=4)
    )
    assert len(b0) == len(b4) == 7
    for x0, x4 in zip(b0, b4):
        assert torch.equal(x0["id"], x4["id"])
        assert torch.equal(x0["label"], x4["label"])
        assert torch.equal(x0["image"], x4["image"])


def test_worker_count_invariance_codec_loader_workers_0_vs_4(tmp_path):
    pytest.importorskip("numba")
    from stable_datasets.codecs import jpeg_restart as fcodec
    from stable_pretraining.tests.support.jpeg_fixtures import frames, restart_coded

    n = 18
    imgs = frames(n=n, h=64, w=64, seed=11)
    coded = restart_coded(imgs, quality=90, subsampling=2)
    path = tmp_path / "jpegs.bin"
    blobs = [j.tobytes() for j, _ in coded]
    pos = np.cumsum([0] + [len(b) for b in blobs[:-1]], dtype=np.int64)
    path.write_bytes(b"".join(blobs))
    buf = np.concatenate([j for j, _ in coded])
    off = np.concatenate(([0], np.cumsum([len(b) for b in blobs], dtype=np.int64)))
    info = fcodec.probe(buf, off)
    seg, seg_off, ok = fcodec.segment_lengths(buf, off, info)
    assert ok.all()
    meta = {k: info[k] for k in ("h", "w", "mcu_h", "mcu_w")}
    meta["sos_end"] = info["sos_end"] - off[:-1]
    records = Records([str(path)], np.zeros(n, np.int64), pos, meta, seg, seg_off, {})

    tf = Compose(RandomResizedCrop(32, scale=(0.25, 0.75)), Flip(p=0.5), Normalize())
    sampler = EpochSampler(n, shuffle=True, seed=55)
    planner = Planner(RestartJpeg(), records, tf, sampler=sampler)
    source = LocalSource(records.files)

    w0 = list(PlanLoader(planner, source, batch_size=4, seed=55, workers=0))
    w4 = list(PlanLoader(planner, source, batch_size=4, seed=55, workers=4))
    assert len(w0) == len(w4) == 5
    for a, b in zip(w0, w4):
        assert a["batch"] == b["batch"]
        assert torch.equal(a["sample_idx"], b["sample_idx"])
        assert torch.equal(a["image"], b["image"])


def test_explain_analyze_reports_live_bytes_reads_units_and_timings(tmp_path):
    rng = np.random.default_rng(12)
    features = Features({"image": Image(encode_format="PNG"), "label": Value("int64")})
    rows = [
        {"image": rng.integers(0, 256, (64, 64, 3), dtype=np.uint8), "label": i}
        for i in range(8)
    ]
    ds = _make_lance_dataset(tmp_path, features, rows)

    tf = Compose(RandomResizedCrop(32), Flip(), Normalize())
    loader = PlanLoader.from_dataset(ds, 4, transforms=tf, shuffle=True, seed=0)

    static_rep = loader.explain(analyze=False)
    assert static_rep.analyze is None
    assert static_rep.transform_report is not None

    live_rep = loader.explain(analyze=True, batches=2)
    assert live_rep.analyze is not None
    a = live_rep.analyze
    assert a.batches == 2
    assert a.samples == 8
    assert a.bytes_read > 0
    assert a.read_calls == 2
    assert a.decoded_units == 8
    assert a.plan_ms >= 0.0 and a.io_ms >= 0.0 and a.decode_ms >= 0.0
    assert a.transform_ms >= 0.0 and a.collate_ms >= 0.0 and a.total_ms > 0.0
    text = str(live_rep)
    assert "bytes_read=" in text and "timings (ms):" in text


def test_indexed_view_column_projection_and_with_transform():
    features = Features(
        {"a": Value("int64"), "b": Value("float32"), "c": Value("string")}
    )
    ds = StableDataset.from_dict(
        {
            "a": list(range(10)),
            "b": [float(i) for i in range(10)],
            "c": [f"s{i}" for i in range(10)],
        },
        features,
    )

    sub = ds.select([2, 5, 7, 9])
    batch = next(
        iter(PlanLoader.from_dataset(sub, 4, columns=["a", "c"], shuffle=False))
    )
    assert set(batch.keys()) == {"a", "c"}
    assert batch["a"].tolist() == [2, 5, 7, 9]
    assert batch["c"] == ["s2", "s5", "s7", "s9"]

    endless = PlanLoader.from_dataset(sub, 2, sampler=Uniform())
    with pytest.raises(TypeError):
        len(endless)
    finite_uniform = PlanLoader.from_dataset(
        sub, 2, sampler="uniform", batches=3, seed=1
    )
    assert len(finite_uniform) == 3
    assert len(list(finite_uniform)) == 3

    ds_tf = sub.with_transform(lambda row: {**row, "a": row["a"] * 10})
    b_tf = next(iter(PlanLoader.from_dataset(ds_tf, 4, shuffle=False)))
    assert b_tf["a"].tolist() == [20, 50, 70, 90]


def test_flat_memory_across_epochs_in_plan_loader(tmp_path):
    features = Features({"id": Value("int64"), "val": Value("float32")})
    rows = [{"id": i, "val": float(i)} for i in range(200)]
    ds = _make_lance_dataset(tmp_path, features, rows)
    loader = PlanLoader.from_dataset(ds, 32, shuffle=True, seed=0)

    for _ in loader:
        pass
    gc.collect()
    tracemalloc.start()
    try:
        base_cur, _ = tracemalloc.get_traced_memory()
        for ep in range(1, 15):
            loader.set_epoch(ep)
            seen = 0
            for batch in loader:
                seen += len(batch["id"])
            assert seen == 200
        gc.collect()
        end_cur, _ = tracemalloc.get_traced_memory()
        assert (end_cur - base_cur) < 1_000_000
    finally:
        tracemalloc.stop()


def _planner(records):
    index = SamplingIndex(np.arange(len(records)), label=np.arange(len(records)) * 10)
    return Planner(RestartJpeg(), records, Compose(RandomResizedCrop(32, scale=(0.1, 0.5)), Flip(), Normalize()),
                   index=index, gap=64)  # fmt: skip


def test_batches_carry_labels_and_follow_their_plan(jpeg_store):  # noqa: F811
    records, full = jpeg_store
    planner = _planner(records)
    batches = list(
        PlanLoader(planner, LocalSource(records.files), 8, seed=3, batches=3)
    )
    assert [b["batch"] for b in batches] == [0, 1, 2]
    for b in batches:
        assert b["image"].shape == (8, 3, 32, 32) and b["image"].dtype == torch.float32
        assert torch.equal(b["label"], b["sample_idx"] * 10)
    rngs = SampleRngs(
        3, 0, 8 + np.arange(8)
    )  # a sampler that draws per batch keys sample i of batch b on b * 8 + i
    plan = planner.plan(np.random.default_rng([3, 1]), 8, draw_rngs=rngs)
    want = torch.stack(
        [
            planner.chain.apply(full[r], plan.params, i)
            for i, r in enumerate(plan.record)
        ]
    )
    assert torch.allclose(
        batches[1]["image"], want, rtol=0, atol=5e-4
    )  # roi_align from a region: float rounding


def _view_chain(named, **kw):
    branch = lambda size: Compose(
        RandomResizedCrop(size, scale=(0.1, 0.5)), Flip(), Normalize()
    )  # noqa: E731
    return MultiView(
        {"a": branch(32), "b": branch(16)} if named else [branch(32), branch(16)], **kw
    )


@pytest.mark.parametrize("reference", [False, True], ids=["fast", "reference"])
@pytest.mark.parametrize("named", [False, True], ids=["list", "named"])
def test_multiview_batches_hold_view_dicts_that_carry_the_row_columns(
    jpeg_store, named, reference
):  # noqa: F811
    records, _ = jpeg_store
    index = SamplingIndex(np.arange(len(records)), label=np.arange(len(records)) * 10)
    planner = Planner(RestartJpeg(), records, _view_chain(named), index=index, gap=64)
    batch = next(
        iter(
            PlanLoader(
                planner,
                LocalSource(records.files),
                4,
                seed=2,
                batches=1,
                reference=reference,
            )
        )
    )
    assert set(batch) == ({"a", "b", "batch"} if named else {"views", "batch"})
    views = [batch["a"], batch["b"]] if named else batch["views"]
    for v, size in zip(views, (32, 16)):
        assert set(v) == {"image", "sample_idx", "label"} and v["image"].shape == (
            4,
            3,
            size,
            size,
        )
        assert torch.equal(v["sample_idx"], views[0]["sample_idx"]) and torch.equal(
            v["label"], v["sample_idx"] * 10
        )


def test_multiview_without_unused_keys_keeps_the_row_columns_at_the_top_level(
    jpeg_store,
):  # noqa: F811
    records, _ = jpeg_store
    planner = Planner(
        RestartJpeg(), records, _view_chain(False, keep_unused=False), gap=64
    )
    batch = next(
        iter(PlanLoader(planner, LocalSource(records.files), 4, seed=2, batches=1))
    )
    assert set(batch) == {"views", "sample_idx", "batch"} and all(
        set(v) == {"image"} for v in batch["views"]
    )


def test_batches_do_not_depend_on_workers(jpeg_store):  # noqa: F811
    records, _ = jpeg_store
    planner = _planner(records)
    source = LocalSource(records.files)
    inline = list(PlanLoader(planner, source, 4, seed=1, batches=5))
    spawned = list(PlanLoader(planner, source, 4, seed=1, batches=5, workers=2))
    assert [b["batch"] for b in spawned] == list(range(5))
    for a, b in zip(inline, spawned):
        assert torch.equal(a["image"], b["image"]) and torch.equal(
            a["sample_idx"], b["sample_idx"]
        )


def test_resume_from_a_batch(jpeg_store):  # noqa: F811
    records, _ = jpeg_store
    planner = _planner(records)
    source = LocalSource(records.files)
    later = next(iter(PlanLoader(planner, source, 4, seed=1, start=3, batches=1)))
    assert later["batch"] == 3
    assert torch.equal(later["image"], build_batch(planner, source, 4, 1, 3)["image"])
    with pytest.raises(TypeError):
        len(PlanLoader(planner, source, 4))


def same(a, b, chain):
    """Equal, to float rounding where roi_align resamples a region (see RandomResizedCrop)."""
    if any(isinstance(op, RandomResizedCrop) for op in chain.ops):
        return torch.allclose(a, b, rtol=0, atol=5e-4)
    return torch.equal(a, b)


class CountingSource(LocalSource):
    def read_into(self, fid, offset, size, buf, dst):
        self.reads = getattr(self, "reads", 0) + len(fid)
        self.bytes = getattr(self, "bytes", 0) + int(np.sum(size))
        return super().read_into(fid, offset, size, buf, dst)


@pytest.fixture(scope="module")
def jpeg_store(tmp_path_factory):
    from stable_datasets.codecs import jpeg_restart as fcodec
    from stable_pretraining.tests.support.jpeg_fixtures import frames, restart_coded

    imgs = frames(n=3, h=136, w=200) + frames(n=2, h=77, w=133, seed=4)
    coded = restart_coded(imgs[:3], quality=90, subsampling=2) + restart_coded(
        imgs[3:], quality=80, subsampling=0
    )
    path = tmp_path_factory.mktemp("jpegs") / "frames.bin"
    pad = 1000  # bytes between records, as in a real file
    blob = b"".join(b"\0" * pad + j.tobytes() for j, _ in coded)
    path.write_bytes(blob)
    sizes = [len(j) for j, _ in coded]
    pos = np.cumsum([pad] + [s + pad for s in sizes[:-1]])
    buf = np.concatenate([j for j, _ in coded])
    off = np.concatenate(([0], np.cumsum(sizes)))
    info = fcodec.probe(buf, off)
    seg, seg_off, ok = fcodec.segment_lengths(buf, off, info)
    assert ok.all()
    meta = {k: info[k] for k in ("h", "w", "mcu_h", "mcu_w")}
    meta["sos_end"] = info["sos_end"] - off[:-1]
    records = Records(
        [str(path)], np.zeros(len(coded), np.int64), pos, meta, seg, seg_off, {}
    )
    full = [
        torch.from_numpy(RestartJpeg.decode_region(j, s, (0, 0, 10**6, 10**6))).permute(
            2, 0, 1
        )
        for j, s in coded
    ]
    return records, full


CHAINS = [
    Compose(RandomResizedCrop(48, scale=(0.05, 0.3)), Flip(), Normalize()),
    Compose(RandomCrop((40, 64))),
    Compose(Flip(p=1.0)),
]


@pytest.mark.parametrize("chain", CHAINS, ids=["rrc", "crop", "whole"])
def test_plan_execution_equals_the_chain_on_whole_images(jpeg_store, chain):
    records, full = jpeg_store
    planner = Planner(RestartJpeg(), records, chain)
    plan = planner.plan(np.random.default_rng(0), 12)
    got = fetch_and_decode(plan, planner, LocalSource(records.files))
    for i, r in enumerate(plan.record):
        want = chain.apply(full[r], plan.params, i)
        assert same(got[i], want, chain), i


def test_small_crops_read_a_fraction_of_the_bytes(jpeg_store):
    records, _ = jpeg_store
    planner = Planner(
        RestartJpeg(),
        records,
        Compose(RandomResizedCrop(32, scale=(0.01, 0.03))),
        gap=16,
    )
    plan = planner.plan(np.random.default_rng(1), 64)
    source = CountingSource(records.files)
    fetch_and_decode(plan, planner, source)
    whole = sum(int(records.meta["sos_end"][r] + records.ragged[records.ragged_off[r] : records.ragged_off[r + 1]].sum())
                for r in plan.record)  # fmt: skip
    assert source.bytes < 0.5 * whole
    assert source.reads < len(plan.piece_unit)


def _gaps_between_reads(plan):
    """Bytes between each read and the next one in the same file."""
    r = plan.reads
    same_file = r.fid[1:] == r.fid[:-1]
    return (r.offset[1:] - (r.offset[:-1] + r.size[:-1]))[same_file]


def test_the_default_gap_merges_restart_markers(jpeg_store):
    """Units of a restart-coded JPEG are 2 bytes apart (the marker between them): a default of 0 reads each alone."""
    records, _ = jpeg_store
    chain = Compose(RandomResizedCrop(32, scale=(0.05, 0.2)))
    assert Planner(RestartJpeg(), records, chain).gap == COALESCE_GAP == 16
    default = Planner(RestartJpeg(), records, chain).plan(np.random.default_rng(2), 32)
    explicit = Planner(RestartJpeg(), records, chain, gap=16).plan(
        np.random.default_rng(2), 32
    )
    off = Planner(RestartJpeg(), records, chain, gap=0).plan(
        np.random.default_rng(2), 32
    )
    for a in ("fid", "offset", "size"):
        assert np.array_equal(getattr(default.reads, a), getattr(explicit.reads, a))
    assert len(default.reads.fid) * 4 < len(off.reads.fid)
    assert (_gaps_between_reads(default) > COALESCE_GAP).all()
    assert (_gaps_between_reads(off) == 2).any()
    wide = Planner(RestartJpeg(), records, chain, gap=1 << 20).plan(
        np.random.default_rng(2), 32
    )
    assert len(wide.reads.fid) == 1 and np.array_equal(wide.boxes, off.boxes)


def test_an_explicit_gap_of_zero_turns_coalescing_off(jpeg_store):
    records, full = jpeg_store
    chain = Compose(RandomResizedCrop(32, scale=(0.05, 0.2)))
    reads, got = {}, {}
    for gap in (None, 0):
        planner = Planner(
            RestartJpeg(), records, chain, **({} if gap is None else {"gap": gap})
        )
        plan = planner.plan(np.random.default_rng(5), 24)
        source = CountingSource(records.files)
        got[gap] = fetch_and_decode(plan, planner, source)
        reads[gap] = source.reads
    assert reads[0] > 4 * reads[None]
    assert all(torch.equal(a, b) for a, b in zip(got[None], got[0]))


def test_sampling_boxes_confine_the_chain(jpeg_store):
    records, full = jpeg_store
    index = SamplingIndex(
        np.array([0, 1, 3]),
        box=np.array([[8, 16, 72, 96], [0, 0, 40, 40], [20, 30, 77, 133]]),
    )
    chain = Compose(RandomCrop((24, 24)))
    planner = Planner(RestartJpeg(), records, chain, index=index, sampler=Uniform())
    plan = planner.plan(np.random.default_rng(3), 20)
    got = fetch_and_decode(plan, planner, LocalSource(records.files))
    for i in range(len(plan)):
        r, (y0, x0, y1, x1) = plan.record[i], index.box[plan.rows[i]]
        assert (plan.boxes[i, :2] >= [y0, x0]).all() and (
            plan.boxes[i, 2:] <= [y1, x1]
        ).all()
        assert torch.equal(
            got[i], chain.apply(full[r][:, y0:y1, x0:x1], plan.params, i)
        )


def test_chunked_volumes(tmp_path):
    rng = np.random.default_rng(0)
    vols = [
        rng.integers(-1000, 1000, s).astype(np.int16)
        for s in [(40, 50, 30), (33, 64, 64), (20, 20, 20)]
    ]
    path = tmp_path / "vols.bin"
    blobs, sizes, shapes, pos, at = [], [], [], [], 0
    for v in vols:
        bl, meta = encode(v, (16, 16, 16), compression="zlib")
        pos.append(at)
        at += sum(len(b) for b in bl)
        blobs += bl
        sizes.append([len(b) for b in bl])
        shapes.append(meta["shape"])
    path.write_bytes(b"".join(blobs))
    ragged = np.concatenate([np.array(s) for s in sizes])
    off = np.concatenate(([0], np.cumsum([len(s) for s in sizes])))
    m = {"shape": np.array(shapes), "chunk": np.full((3, 3), 16)}
    records = Records([str(path)], np.zeros(3, np.int64), np.array(pos), m, ragged, off,
                      {"dtype": "<i2", "compression": "zlib"})  # fmt: skip
    chain = Compose(RandomCrop((16, 24, 16)))
    planner = Planner(Chunks(), records, chain)
    plan = planner.plan(np.random.default_rng(1), 10)
    got = fetch_and_decode(plan, planner, LocalSource(records.files))
    for i, r in enumerate(plan.record):
        assert torch.equal(
            got[i], chain.apply(torch.from_numpy(vols[r])[None], plan.params, i)
        )


def test_weighted_follows_weights_and_uniform_is_seeded():
    index = SamplingIndex(np.arange(4), weight=np.array([0.0, 1.0, 3.0, 0.0]))
    rows = Weighted().draw(np.random.default_rng(0), index, 40_000)
    counts = np.bincount(rows, minlength=4) / len(rows)
    assert counts[0] == 0 and counts[3] == 0 and abs(counts[2] - 0.75) < 0.01
    whole = SamplingIndex.whole(10)
    a = Uniform().draw(np.random.default_rng(5), whole, 50)
    assert (
        np.array_equal(a, Uniform().draw(np.random.default_rng(5), whole, 50))
        and a.max() < 10
    )


def test_class_balanced_draws_each_label_equally():
    label = np.array([0] * 90 + [1] * 9 + [2])
    rows = ClassBalanced().draw(
        np.random.default_rng(0), SamplingIndex(np.arange(100), label=label), 30_000
    )
    freq = np.bincount(label[rows]) / len(rows)
    assert np.allclose(freq, 1 / 3, atol=0.015)


def test_clip_windows_strided_every_start():
    index = ClipWindows(frames=4, stride=2, mode="strided", hop=1).index(
        [10, 3, 7]
    )  # a window spans 7 frames
    assert np.bincount(index.record, minlength=3).tolist() == [4, 0, 1]
    assert index.box.tolist() == [[0, 7], [1, 8], [2, 9], [3, 10], [0, 7]]


def test_clip_windows_modes():
    lengths = [20, 5, 9]
    strided = ClipWindows(frames=4, mode="strided").index(
        lengths
    )  # back to back: 5 windows, 1, 2
    assert strided.record.tolist() == [0] * 5 + [1] + [2] * 2
    assert strided.box[:, 0].tolist() == [0, 4, 8, 12, 16, 0, 0, 4]
    uniform = ClipWindows(frames=4, stride=2, mode="uniform", clips=3).index(
        lengths
    )  # span 7: video 1 is too short
    assert uniform.record.tolist() == [0] * 3 + [2] * 3 and uniform.box[
        :, 0
    ].tolist() == [0, 6, 13, 0, 1, 2]
    centre = ClipWindows(frames=4, mode="uniform").index([10])
    assert centre.box.tolist() == [[3, 7]]
    rand = ClipWindows(frames=4, stride=2).index(lengths)
    assert rand.box is None and rand.record.tolist() == [0, 2]


def test_clip_windows_start_is_seeded_and_fits():
    w = ClipWindows(frames=4, stride=2)
    lo, hi = np.zeros(200, np.int64), np.full(200, 10, np.int64)
    start = w.start(np.random.default_rng(1), lo, hi)
    assert np.array_equal(start, w.start(np.random.default_rng(1), lo, hi))
    assert (
        start.min() == 0 and start.max() == 3 and w.frame_ids(start[:2]).shape == (2, 4)
    )
    assert w.start(
        np.random.default_rng(1), np.array([5]), np.array([12])
    ).tolist() == [5]  # exactly one window


def test_aligned_clip_windows_start_on_the_grid():
    w = ClipWindows(frames=4, stride=2, align=8)  # a window spans 7 frames
    lo, hi = np.zeros(300, np.int64), np.full(300, 30, np.int64)
    start = w.start(np.random.default_rng(1), lo, hi)
    assert set(start.tolist()) == {
        0,
        8,
        16,
    }  # the multiples of 8 that leave room for 7 frames before 30
    assert np.array_equal(start, w.start(np.random.default_rng(1), lo, hi))
    box = w.start(np.random.default_rng(1), np.array([5, 9]), np.array([12, 16]))
    assert box.tolist() == [
        5,
        9,
    ]  # a box that is exactly one window keeps its start, aligned or not
    off = w.start(np.random.default_rng(2), np.full(200, 3), np.full(200, 40))
    assert (
        set(off.tolist()) == {8, 16, 24, 32} and (off % 8 == 0).all()
    )  # from the first multiple at or after lo


def test_aligned_windows_leave_unaligned_ones_alone_and_fix_the_fixed_modes():
    plain = ClipWindows(frames=4, stride=2)
    assert plain.grid == 1 and plain.resolve(16) is plain
    lo, hi = np.zeros(50, np.int64), np.full(50, 40, np.int64)
    assert np.array_equal(
        plain.start(np.random.default_rng(3), lo, hi),
        ClipWindows(4, 2, align=1).start(np.random.default_rng(3), lo, hi),
    )
    uniform = ClipWindows(frames=4, stride=2, mode="uniform", clips=3, align=8).index(
        [40]
    )  # span 7, room 33
    assert (
        uniform.box[:, 0].tolist() == [0, 16, 32]
        and (uniform.box[:, 1] - uniform.box[:, 0] == 7).all()
    )
    strided = ClipWindows(frames=4, mode="strided", hop=3, align=4).index([20])
    assert (strided.box[:, 0] % 4 == 0).all() and strided.box[:, 0].tolist() == [
        0,
        0,
        4,
        8,
        12,
        12,
    ]  # 0, 3, ..., 15 floored


def test_keyframe_alignment_needs_the_stores_keyint():
    w = ClipWindows(frames=4, align="keyframe")
    assert (
        w.resolve(16).align == 16
        and w.resolve(1).align is None
        and w.resolve(16).grid == 16
    )
    with pytest.raises(ValueError, match="keyframe interval"):
        w.start(np.random.default_rng(0), np.zeros(1, np.int64), np.full(1, 40))
    with pytest.raises(ValueError, match="keyframe interval"):
        w.index([40])
    for bad in (0, -4, "gop", 2.5):
        with pytest.raises(ValueError, match="align"):
            ClipWindows(frames=4, align=bad)


def test_bad_windows_indexes_and_samplers():
    with pytest.raises(ValueError, match="no video has"):
        ClipWindows(frames=8).index([3, 4])
    with pytest.raises(ValueError, match="mode"):
        ClipWindows(frames=2, mode="all")
    with pytest.raises(ValueError, match="rows"):
        SamplingIndex(np.arange(3), label=np.arange(2))
    with pytest.raises(ValueError, match=">= 0"):
        SamplingIndex(np.arange(2), weight=np.array([1.0, -1.0]))
    with pytest.raises(ValueError, match="weight column"):
        Weighted().draw(np.random.default_rng(0), SamplingIndex.whole(3), 1)


def test_epoch_sampler_without_replacement_and_epoch_change():
    s = EpochSampler(50, shuffle=True, seed=42, epoch=0)
    assert len(s) == 50

    ep0_a = list(s)
    ep0_b = list(s)
    assert ep0_a == ep0_b
    assert sorted(ep0_a) == list(range(50))
    assert ep0_a != list(range(50))

    s.set_epoch(1)
    ep1 = list(s)
    assert sorted(ep1) == list(range(50))
    assert ep1 != ep0_a

    s2 = EpochSampler(50, shuffle=True, seed=42, epoch=1)
    assert list(s2) == ep1

    seq = EpochSampler(12, shuffle=False, seed=99, epoch=5)
    assert list(seq) == list(range(12))


@pytest.mark.parametrize("world_size,n", [(2, 40), (4, 37), (4, 3)])
def test_ddp_exact_once_per_epoch_coverage(world_size, n):
    for epoch in (0, 1, 2):
        per_rank = []
        for rank in range(world_size):
            s = EpochSampler(
                n,
                shuffle=True,
                seed=7,
                epoch=epoch,
                rank=rank,
                world_size=world_size,
                drop_last=False,
            )
            rows = list(s)
            assert len(rows) == len(s) == s.shard_size(n)
            per_rank.append(rows)

        all_seen = [idx for rows in per_rank for idx in rows]
        assert len(all_seen) == n
        assert set(all_seen) == set(range(n))
        lengths = [len(rows) for rows in per_rank]
        assert max(lengths) - min(lengths) <= 1


def test_ddp_drop_last_keeps_equal_batch_counts_across_ranks():
    n, world_size = 39, 4
    batch_size = 4
    samplers = [
        EpochSampler(
            n,
            shuffle=True,
            seed=11,
            epoch=0,
            rank=r,
            world_size=world_size,
            drop_last=True,
        )
        for r in range(world_size)
    ]
    batch_counts = [s.num_batches(n, batch_size) for s in samplers]
    assert len(set(batch_counts)) == 1
    seen = []
    for s in samplers:
        nb = s.num_batches(n, batch_size)
        for b in range(nb):
            rows = s.batch_rows(n, batch_size, b)
            assert len(rows) == batch_size
            seen.extend(rows.tolist())
    assert len(seen) == len(set(seen))
    assert len(seen) == world_size * batch_counts[0] * batch_size


def test_epoch_sampler_unbound_len_and_pickle_freezes_rank():
    unbound = EpochSampler(shuffle=True, seed=5, rank=1, world_size=4)
    with pytest.raises(TypeError):
        len(unbound)
    with pytest.raises(TypeError):
        list(unbound)

    assert unbound.shard_size(20) == 5
    rows_before = unbound.epoch_rows(20).copy()
    restored = pickle.loads(pickle.dumps(unbound))
    assert restored.rank == 1
    assert restored.world_size == 4
    assert restored._cache_rows is None
    np.testing.assert_array_equal(restored.epoch_rows(20), rows_before)


def test_coerce_sampler_variants():
    assert isinstance(coerce_sampler(None, num_samples=10), EpochSampler)
    assert coerce_sampler("epoch", num_samples=10).shuffle is True
    assert coerce_sampler("sequential", num_samples=10).shuffle is False
    assert [
        type(coerce_sampler(k)) for k in ("uniform", "weighted", "class_balanced")
    ] == [
        Uniform,
        Weighted,
        ClassBalanced,
    ]
    custom = Uniform()
    assert coerce_sampler(custom) is custom
    with pytest.raises(ValueError, match="Unknown sampler"):
        coerce_sampler("not_a_sampler")
    with pytest.raises(TypeError):
        coerce_sampler(123)  # type: ignore[arg-type]


def test_epoch_sampler_draw_interface():
    idx = SamplingIndex.whole(10)
    s = EpochSampler(10, shuffle=True, seed=3)
    got = s.draw(np.random.default_rng(0), idx, 6)
    assert len(got) == 6
    assert len(set(got.tolist())) == 6
    np.testing.assert_array_equal(got, s.epoch_rows(10)[:6])


def test_epoch_sampler_flat_memory_across_epochs():
    n = 50_000
    s = EpochSampler(n, shuffle=True, seed=0)
    s.epoch_rows(n)  # warm up
    gc.collect()
    tracemalloc.start()
    try:
        base_cur, _ = tracemalloc.get_traced_memory()
        for ep in range(1, 30):
            s.set_epoch(ep)
            rows = s.epoch_rows(n)
            assert len(rows) == n
            del rows
        gc.collect()
        end_cur, _ = tracemalloc.get_traced_memory()
        # 50k int64 is ~400 KB; 30 epochs must NOT retain ~12 MB.
        assert (end_cur - base_cur) < 1_500_000
    finally:
        tracemalloc.stop()
