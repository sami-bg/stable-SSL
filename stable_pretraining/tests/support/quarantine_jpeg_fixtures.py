"""JPEG bytes and a tiny builder for fallback-warning loader tests."""

from __future__ import annotations

import io
from typing import ClassVar

import numpy as np
from PIL import Image as PILImage

from stable_datasets import (
    BaseDatasetBuilder,
    ClassLabel,
    DatasetInfo,
    DatasetSource,
    Features,
    Image,
    Version,
)
from stable_datasets.codecs import ImagePrep
from stable_datasets.core.splits import SplitGenerator


def _pixels(size=(32, 32), seed=0) -> np.ndarray:
    return (np.random.RandomState(seed).rand(size[1], size[0], 3) * 255).astype(
        np.uint8
    )


def _save(img: PILImage.Image, **kwargs) -> bytes:
    out = io.BytesIO()
    img.save(out, "JPEG", **kwargs)
    return out.getvalue()


def baseline(seed=0, size=(32, 32)) -> bytes:
    return _save(PILImage.fromarray(_pixels(size, seed)), quality=92)


def restart_coded(seed=0, size=(32, 32)) -> bytes:
    return ImagePrep(restart_interval=1).recode(baseline(seed, size))


def progressive(seed=0) -> bytes:
    return _save(PILImage.fromarray(_pixels(seed=seed)), quality=92, progressive=True)


def rotated(seed=0, orientation=6, size=(48, 32)) -> bytes:
    exif = PILImage.Exif()
    exif[0x0112] = orientation
    return _save(PILImage.fromarray(_pixels(size, seed)), quality=92, exif=exif)


class Scrape(BaseDatasetBuilder):
    """Builder whose ``items`` class attribute supplies raw JPEG bytes."""

    VERSION = Version("0.0.0")
    SOURCE = DatasetSource(homepage="https://example.com", assets={}, citation="TBD")
    items: ClassVar[list] = []

    def _info(self):
        return DatasetInfo(
            features=Features({"image": Image(), "label": ClassLabel(names=["a", "b"])})
        )

    def _split_generators(self):
        return [SplitGenerator("train", {})]

    def _iter_examples(self):
        for i, value in enumerate(type(self).items):
            yield f"item-{i}", {"image": value, "label": i % 2}
