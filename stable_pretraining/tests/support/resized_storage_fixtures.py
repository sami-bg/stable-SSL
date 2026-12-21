"""Build a small ``ResizedImageStorage`` Lance dataset for loader tests."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image as PILImage

from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import ClassLabel, DatasetInfo, Features, Image, Value
from stable_datasets.storage import ResizedImageStorage

pytest.importorskip("numba")

NAMES = ["a", "b", "c"]
FEATURES = Features(
    {"image": Image(), "label": ClassLabel(names=NAMES), "id": Value("int64")}
)


def png(i: int, size: tuple[int, int]) -> bytes:
    yy, xx = np.mgrid[: size[1], : size[0]]
    arr = (
        np.stack([xx * 3 + i * 8, yy * 4 + i * 6, (xx + yy) * 2 + i * 9], -1)
        .clip(0, 255)
        .astype(np.uint8)
    )
    out = io.BytesIO()
    PILImage.fromarray(arr).save(out, "PNG")
    return out.getvalue()


def build(
    tmp_path, storage: ResizedImageStorage, *, n=12, size=(48, 36), features=FEATURES
) -> StableDataset:
    rows = [{"image": png(i, size), "label": i % 3, "id": i} for i in range(n)]
    meta = storage.write(enumerate(rows), features, str(tmp_path / "store"))
    opened = open_cache(meta.cache_dir, features)
    return StableDataset(
        features=features,
        info=DatasetInfo(features=features),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=opened.storage,
    )
