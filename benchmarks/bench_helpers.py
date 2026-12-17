"""Shared helpers for dataloading benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightning as pl
import numpy as np
import torch
from stable_datasets import (
    DatasetInfo,
    Features,
    Image,
    ResizedImageStorage,
    StableDataset,
    Value,
)
from stable_datasets.core.cache import open_cache
from stable_datasets.storage import RowStorage

_SYNTH_FEATURES = Features(
    {"image": Image(), "label": Value("int64"), "id": Value("int64")}
)


def synthetic_jpeg(i: int) -> bytes:
    """Photograph-like JPEG bytes for synthetic benchmark corpora."""
    from io import BytesIO

    from PIL import Image as PILImage

    rng = np.random.default_rng(i)
    h, w = int(rng.integers(330, 500)), int(rng.integers(400, 640))
    field = rng.uniform(0, 255, (h // 24 + 2, w // 24 + 2, 3)).astype(np.uint8)
    pixels = np.asarray(
        PILImage.fromarray(field).resize((w, h), PILImage.BICUBIC), dtype=np.float32
    )
    pixels += rng.normal(0, 4, pixels.shape)
    out = BytesIO()
    PILImage.fromarray(pixels.clip(0, 255).astype(np.uint8)).save(
        out,
        "JPEG",
        quality=int(rng.choice([75, 85, 90, 92, 95])),
        subsampling=int(rng.choice([2, 2, 2, 2, 1, 0])),
    )
    return out.getvalue()


@dataclass
class SyntheticBenchData:
    files: list[str]
    plain: StableDataset
    restart: StableDataset


def _open_row_cache(cache_dir: str) -> StableDataset:
    opened = open_cache(cache_dir, _SYNTH_FEATURES)
    return StableDataset(
        features=_SYNTH_FEATURES,
        info=DatasetInfo(features=_SYNTH_FEATURES),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=opened.storage,
    )


def build_data(root: Path, n: int) -> SyntheticBenchData:
    """``n`` JPEG files plus plain and restart-JPEG row stores under ``root``."""
    marker = root / "DONE"
    if not marker.exists() or marker.read_text() != str(n):
        jpg = root / "jpg"
        jpg.mkdir(parents=True, exist_ok=True)
        blobs = [synthetic_jpeg(i) for i in range(n)]
        for i, blob in enumerate(blobs):
            (jpg / f"{i:06d}.jpg").write_bytes(blob)

        def rows():
            for i, blob in enumerate(blobs):
                yield (i, {"image": blob, "label": i % 1000, "id": i})

        for name, storage in (
            ("plain", RowStorage()),
            ("restart", ResizedImageStorage()),
        ):
            storage.write(rows(), _SYNTH_FEATURES, str(root / name))
        marker.write_text(str(n))
    files = sorted(str(p) for p in (root / "jpg").glob("*.jpg"))
    return SyntheticBenchData(
        files,
        _open_row_cache(str(root / "plain")),
        _open_row_cache(str(root / "restart")),
    )


class LoaderDataModule(pl.LightningDataModule):
    """Lightning wrapper when ``train`` is a ``PlanLoader`` (not a ``torch DataLoader``)."""

    def __init__(self, train_loader: Any, val_loader: Any | None = None) -> None:
        super().__init__()
        self._train = train_loader
        self._val = val_loader

    def train_dataloader(self) -> Any:
        return self._train

    def val_dataloader(self) -> Any:
        return self._val


def batch_image_counts(
    batch: dict | list,
    expected_views: int,
    unique_batch_size: int | None = None,
) -> tuple[int, int]:
    """Return ``(unique_images, total_augmented_samples)`` for a collated batch."""
    if expected_views > 1 and isinstance(batch, dict) and "views" in batch:
        views = batch["views"]
        if not views:
            raise ValueError("batch['views'] is empty")
        first = views[0]
        if isinstance(first, dict) and "image" in first:
            batch_size = int(first["image"].shape[0])
        else:
            raise ValueError("expected each view dict to contain 'image'")
        return batch_size, batch_size * len(views)
    if expected_views > 1 and isinstance(batch, list):
        batch_size = int(batch[0]["image"].shape[0])
        return batch_size, batch_size * len(batch)
    if (
        expected_views > 1
        and isinstance(batch, dict)
        and isinstance(batch.get("image"), list)
    ):
        batch_size = int(batch["image"][0].shape[0])
        return batch_size, batch_size * len(batch["image"])
    if unique_batch_size is not None:
        total = int(batch["image"].shape[0])
        return unique_batch_size, total
    batch_size = int(batch["image"].shape[0])
    return batch_size, batch_size


def transfer_batch_tensors(
    batch: dict | list,
    device: str,
    expected_views: int,
) -> None:
    """Move batch images (and labels) to ``device`` when needed."""
    if device != "cuda":
        return

    def _maybe_to(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.is_cuda:
            return tensor
        return tensor.to(device, non_blocking=True)

    if expected_views > 1 and isinstance(batch, dict) and "views" in batch:
        for view in batch["views"]:
            if isinstance(view, dict):
                if "image" in view:
                    view["image"] = _maybe_to(view["image"])
                if "label" in view and isinstance(view["label"], torch.Tensor):
                    view["label"] = _maybe_to(view["label"])
        if "label" in batch and isinstance(batch["label"], torch.Tensor):
            batch["label"] = _maybe_to(batch["label"])
        return
    if expected_views > 1 and isinstance(batch, list):
        for view in batch:
            view["image"] = _maybe_to(view["image"])
        return
    if (
        expected_views > 1
        and isinstance(batch, dict)
        and isinstance(batch.get("image"), list)
    ):
        batch["image"] = [_maybe_to(img) for img in batch["image"]]
        return
    batch["image"] = _maybe_to(batch["image"])
    if "label" in batch and isinstance(batch["label"], torch.Tensor):
        batch["label"] = _maybe_to(batch["label"])
