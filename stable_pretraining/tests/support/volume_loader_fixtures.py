"""VolumeStorage helpers for loader patch-mask tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("zstandard")
pytest.importorskip("lz4")

import stable_datasets.codecs.volume as volume_codec
import stable_datasets.codecs.volume_gather as volume_gather
from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import DatasetInfo, Features, Volume
from stable_datasets.storage import VolumeStorage

from stable_pretraining.data.loader import PlanLoader

SHAPES = [(20, 24, 18), (33, 17, 25), (16, 16, 16), (40, 21, 19)]
CHUNK = 8
ALIGNED = [(48, 48, 48), (64, 64, 64), (48, 64, 48), (64, 48, 64)]


def volume(i: int) -> np.ndarray:
    shape = SHAPES[i % len(SHAPES)]
    return np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)


def mask_of(i: int) -> np.ndarray:
    shape = SHAPES[i % len(SHAPES)]
    out = np.zeros(shape, np.uint8)
    corner = np.array([3 + i, 4, 5])
    out[tuple(slice(c, c + 4) for c in corner)] = 1 + i % 2
    return out


def build(
    tmp_path,
    storage=None,
    *,
    n=8,
    features=None,
    rows=None,
    name="store",
) -> StableDataset:
    storage = storage or VolumeStorage(chunk=CHUNK)
    default_features = Features(
        {
            "image": Volume("float32", chunk=CHUNK),
            "mask": Volume("uint8", kind="label", chunk=CHUNK),
        }
    )
    features = features or default_features
    rows = rows or [{"image": volume(i), "mask": mask_of(i)} for i in range(n)]
    features = storage.apply(features)
    meta = storage.write(enumerate(rows), features, str(tmp_path / name))
    opened = open_cache(meta.cache_dir, features)
    return StableDataset(
        features=features,
        info=DatasetInfo(features=features),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=opened.storage,
        _cache_dir=Path(meta.cache_dir),
    )


@pytest.fixture(params=["native", "python"])
def decoder(request, monkeypatch):
    if request.param == "python":
        monkeypatch.setattr(volume_gather, "native", lambda: None)
    return request.param


def spy_chunk_decodes(monkeypatch, decoder: str) -> list[int]:
    sizes: list[int] = []
    if decoder == "python":
        from stable_datasets.codecs import decompressor

        def counting(name):
            inner = decompressor(name)
            return lambda data: (sizes.append(len(data)), inner(data))[1]

        monkeypatch.setattr(volume_codec, "_decompressor", counting)
        return sizes
    real_gather = volume_gather.gather

    def spy(lib, out, blob, off, length, *args, **kw):
        count = real_gather(lib, out, blob, off, length, *args, **kw)
        present = np.asarray(length)[np.asarray(off) >= 0]
        assert count == len(present)
        sizes.extend(int(x) for x in present)
        return count

    monkeypatch.setattr(volume_gather, "gather", spy)
    return sizes


def make(tmp_path_factory, shapes, *, n=4, name="v"):
    feats = {"image": Volume("float32", chunk=CHUNK)}
    rows = []
    for i in range(n):
        shape = shapes[i % len(shapes)]
        full = (np.arange(int(np.prod(shape)), dtype=np.float32) + 7 * i).reshape(shape)
        rows.append({"image": full})
    return build(
        tmp_path_factory.mktemp(name),
        VolumeStorage(chunk=CHUNK),
        n=n,
        features=Features(feats),
        rows=rows,
        name=name,
    )


@pytest.fixture(scope="module")
def aligned(tmp_path_factory):
    return make(tmp_path_factory, ALIGNED, name="aligned")


def patchify(vol_arr: np.ndarray, patch, idx) -> np.ndarray:
    grid = tuple(s // p for s, p in zip(vol_arr.shape[1:], patch))
    out = []
    for flat in idx:
        coord = np.unravel_index(int(flat), grid)
        sl = tuple(slice(c * p, (c + 1) * p) for c, p in zip(coord, patch))
        out.append(vol_arr[(slice(None), *sl)].reshape(-1))
    return np.stack(out)


def analyze(ds, tf, batch_size=4, **kw):
    return (
        PlanLoader.from_dataset(ds, batch_size, transforms=tf, **kw)
        .explain(analyze=True, batches=1)
        .analyze
    )
