"""``PlanLoader.from_dataset`` routes codec stores through ``decode_session``.

A layout that returns a decode session is planned (GPU codec, selective regions, temporal
frame positions, ``cpu_decode_fraction``). A layout that returns none stays on the row
formatter and refuses a decode split.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import stable_pretraining.data.pipeline as T
from stable_pretraining.data.loader import ClipWindows, PlanLoader, Uniform
from stable_pretraining.data.loader import plan as plan_mod
from stable_pretraining.data.loader.sampling import EpochSampler, SamplingIndex
from stable_pretraining.tests.unit.loader.test_cuda_stages import fake_cuda  # noqa: F401


pytest.importorskip("stable_datasets")

from stable_datasets.codecs import RestartJpeg, get  # noqa: E402


class _Store:
    def __init__(self, session):
        self.session = session
        self.seen: dict = {}

    def decode_session(self, dataset, **kwargs):
        self.seen = kwargs
        return self.session


class _Dataset:
    is_built = True
    _transform = None

    def __init__(self, session, features):
        self.storage = _Store(session)
        self.features = features


def _session(codec, *, column, windows=None, n=2):
    return SimpleNamespace(
        codec=codec,
        records=SimpleNamespace(meta={}, static={}),
        index=SamplingIndex.whole(n),
        source=object(),
        sampler=Uniform(),
        column=column,
        windows=windows,
    )


def _loader(session, features, transforms, **kwargs):
    return PlanLoader.from_dataset(
        _Dataset(session, features), 2, transforms=transforms, **kwargs
    )


def test_codec_session_index_overrides_the_session_index():
    session = _session(RestartJpeg(), column="image", n=4)
    subset = SamplingIndex.whole(2)
    loader = _loader(
        session, {"image": object()}, T.Resize(8), index=subset, shuffle=True
    )
    assert len(loader.planner.index) == 2
    assert len(loader) == 1


def test_codec_session_shuffle_is_one_epoch_of_this_loaders_sampler():
    session = _session(RestartJpeg(), column="image", n=4)
    session.sampler = object()
    loader = _loader(session, {"image": object()}, T.Resize(8), shuffle=True)
    assert isinstance(loader.sampler, EpochSampler)
    assert len(loader) == 2


def test_row_storage_still_refuses_a_decode_split():
    ds = _Dataset(None, {"image": object()})

    def decode_session(dataset, **kwargs):
        return None

    ds.storage.decode_session = decode_session
    with pytest.raises(ValueError, match="no GPU decoder"):
        PlanLoader.from_dataset(ds, 2, device="cuda", cpu_decode_fraction=0.5)


def test_resized_image_session_is_a_codec_loader_not_the_row_formatter():
    codec = RestartJpeg()
    session = _session(codec, column="image")
    loader = _loader(
        session,
        {"image": object()},
        T.Compose(T.Resize(64), T.PatchMask(16, keep_ratio=0.25)),
    )
    assert loader._dataset_spec is None
    assert loader.planner is not None
    assert loader.planner.codec is codec
    assert loader.key == "image"
    # Resize reads the whole frame (its apply cannot start from a partial region), so a
    # following PatchMask does not turn the decode into selective MCUs.
    report = loader.planner.chain.explain()
    assert not report.partial_decode
    assert report.branches[0].decode_site == "full_frame (Resize)"


def test_patch_mask_alone_is_selective_mcu_decode():
    chain = T.PatchMask(16, keep_ratio=0.25)
    report = chain.explain()
    assert report.sparse_patches and report.partial_decode
    assert "full_frame" not in report.branches[0].decode_site
    loader = _loader(
        _session(RestartJpeg(), column="image"), {"image": object()}, chain
    )
    assert loader.planner.full_decode is False
    assert loader.explain().transform_report.sparse_patches


@pytest.mark.usefixtures("fake_cuda")
@pytest.mark.parametrize(
    ("codec_name", "decoder"),
    [
        ("h264", "gpu_h264"),
        ("mp4-clips", "nvdec_pool"),
        ("video-jpeg", "video.jpeg_gpu_canvas"),
    ],
)
def test_video_session_selects_the_gpu_codec_and_keeps_clip_windows(
    codec_name, decoder
):
    windows = ClipWindows(8, 2)
    chain = T.Compose(
        T.UniformTemporalSubsample(4, source="video"),
        T.RandomResizedCrop((24, 24), source="video"),
        T.Flip(p=0.5, source="video"),
        T.Normalize(source="video"),
    )
    session = _session(get(codec_name), column="video", windows=windows)
    dataset = _Dataset(session, {"video": object()})
    loader = PlanLoader.from_dataset(
        dataset,
        2,
        transforms=chain,
        device="cuda",
        frames=8,
        stride=2,
        cpu_decode_fraction=0.5,
    )
    assert loader._dataset_spec is None
    assert loader.planner.codec.name == codec_name
    assert loader.planner.windows is windows
    assert loader.codec_stage == "bytes"
    assert loader.decode_split is not None
    assert loader.video_decoder() == decoder
    assert dataset.storage.seen["frames"] == 8 and dataset.storage.seen["stride"] == 2
    report = loader.explain().transform_report
    assert report.temporal_pushdown and report.union_decode is False
    assert "temporal_pushdown" in report.branches[0].decode_site


def test_clip_plan_asks_for_frame_positions(monkeypatch):
    seen = []

    def spy(chain, n):
        seen.append(n)
        return [0, 2]

    def stop(*args, **kwargs):
        raise RuntimeError("past frame positions")

    monkeypatch.setattr(plan_mod, "_frame_positions", spy)
    monkeypatch.setattr(plan_mod, "decode_plan", stop)
    windows = ClipWindows(4, 2)
    codec = SimpleNamespace(
        name="h264",
        lead_dims=1,
        dct_scale="1/1",
        shapes=lambda meta, record: np.tile(
            np.array([[16, 32, 32]], np.int64), (len(record), 1)
        ),
    )
    planner = plan_mod.Planner(
        codec,
        SimpleNamespace(meta={}),
        T.UniformTemporalSubsample(3),
        index=SamplingIndex.whole(1),
        sampler=Uniform(),
        windows=windows,
    )
    with pytest.raises(RuntimeError, match="past frame positions"):
        planner.plan(np.random.default_rng(0), 1)
    assert seen == [windows.frames]


@pytest.mark.usefixtures("fake_cuda")
def test_cpu_decode_fraction_uses_the_codec_session():
    chain = T.Compose(T.RandomResizedCrop((16, 16)), T.Flip(), T.Normalize())
    loader = _loader(
        _session(RestartJpeg(), column="image"),
        {"image": object()},
        chain,
        device="cuda",
        cpu_decode_fraction=0.5,
    )
    assert loader._dataset_spec is None
    assert loader.codec_stage == "bytes"
    assert loader.decode_split is not None
    assert loader.decode_split.share == 0.5


def test_spt_samplers_are_not_forwarded_into_a_video_session():
    """``VideoStorage.decode_session`` runs the dataset package's ``coerce_sampler``, which rejects this package's samplers."""
    from stable_datasets.loading.sampling import coerce_sampler as sds_coerce
    from stable_datasets.storage.video import VideoStorage

    captured: list[dict] = []

    class _Recording(VideoStorage):
        def decode_session(self, dataset, **kwargs):
            sds_coerce(
                kwargs.get("sampler"),
                num_samples=2,
                shuffle=kwargs.get("shuffle", False),
                seed=kwargs.get("seed", 0),
            )
            captured.append(kwargs)
            return _session(get("h264"), column="video", windows=ClipWindows(4, 1))

    for sampler in (Uniform(), EpochSampler(shuffle=True, seed=1)):
        captured.clear()
        dataset = _Dataset(None, {"video": object()})
        dataset.storage = _Recording()
        loader = PlanLoader.from_dataset(
            dataset,
            2,
            transforms=T.Resize(8, source="video"),
            sampler=sampler,
            shuffle=True,
            seed=1,
            frames=4,
            stride=1,
            shuffle_options={"window": 32},
        )
        seen = captured[-1]
        assert seen["sampler"] is None
        assert seen["shuffle"] is True and seen["seed"] == 1
        assert seen["shuffle_options"] == {"window": 32}
        assert loader._dataset_spec is None
        assert loader.sampler is sampler
