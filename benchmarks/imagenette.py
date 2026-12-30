"""FastAI Imagenette-320 source for torchvision and PlanLoader benchmarks."""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path
from typing import Literal

from stable_datasets import DatasetInfo, Features, Image, StableDataset, Value
from stable_datasets.core.cache import open_cache
from stable_datasets.storage import RowStorage
from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder

from benchmarks.utils import get_data_dir

IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
ARCHIVE_NAME = "imagenette2-320.tgz"
EXTRACT_NAME = "imagenette2-320"
FEATURES = Features({"image": Image(), "label": Value("int64"), "id": Value("int64")})
SplitName = Literal["train", "validation"]
_SPLIT_FOLDER: dict[SplitName, str] = {"train": "train", "validation": "val"}


def imagenette_cache_root(data_root: Path | None = None) -> Path:
    return Path(data_root) if data_root is not None else get_data_dir("imagenette")


def ensure_imagenette_extracted(data_root: Path | None = None) -> Path:
    """Download and extract Imagenette-320 once; return the extracted root."""
    cache = imagenette_cache_root(data_root)
    cache.mkdir(parents=True, exist_ok=True)
    extracted = cache / EXTRACT_NAME
    stamp = cache / ".extracted"
    if stamp.exists() and extracted.is_dir():
        return extracted
    archive = cache / ARCHIVE_NAME
    if not archive.exists():
        urllib.request.urlretrieve(IMAGENETTE_URL, archive)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(cache, filter="data")
    stamp.write_text("ok")
    return extracted


def _open_row_store(store_dir: Path) -> StableDataset:
    opened = open_cache(str(store_dir), FEATURES)
    return StableDataset(
        features=FEATURES,
        info=DatasetInfo(features=FEATURES),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=opened.storage,
    )


def _write_split_row_store(
    split: SplitName, extracted_root: Path, store_dir: Path
) -> None:
    marker = store_dir / "DONE"
    if marker.exists():
        return
    folder = extracted_root / _SPLIT_FOLDER[split]
    image_folder = ImageFolder(str(folder))

    def rows():
        for idx, (path, label) in enumerate(image_folder.samples):
            yield (
                idx,
                {
                    "image": Path(path).read_bytes(),
                    "label": int(label),
                    "id": int(idx),
                },
            )

    store_dir.parent.mkdir(parents=True, exist_ok=True)
    RowStorage().write(rows(), FEATURES, str(store_dir))
    marker.write_text(str(len(image_folder)))


def open_imagenette_stable(
    split: SplitName, data_root: Path | None = None
) -> StableDataset:
    """Materialized ``StableDataset`` row store for one Imagenette split."""
    cache = imagenette_cache_root(data_root)
    extracted = ensure_imagenette_extracted(cache)
    store_dir = cache / "rowstore" / split
    _write_split_row_store(split, extracted, store_dir)
    return _open_row_store(store_dir)


def train_sample_count(data_root: Path | None = None) -> int:
    folder = ensure_imagenette_extracted(imagenette_cache_root(data_root)) / "train"
    return len(ImageFolder(str(folder)))


class ImagenetteDictDataset(Dataset):
    """``ImageFolder`` wrapped as ``{"image", "label"}`` dicts for torchvision transforms."""

    def __init__(
        self,
        split: SplitName,
        transform=None,
        gpu_transform=None,
        data_root: Path | None = None,
    ) -> None:
        extracted = ensure_imagenette_extracted(imagenette_cache_root(data_root))
        self._folder = ImageFolder(
            str(extracted / _SPLIT_FOLDER[split]), transform=None
        )
        self.transform = transform
        self.gpu_transform = gpu_transform

    def __len__(self) -> int:
        return len(self._folder)

    def __getitem__(self, idx: int) -> dict:
        image, label = self._folder[idx]
        sample = {"image": image, "label": label}
        if self.transform is not None:
            return self.transform(sample)
        return sample


def plan_two_view_train_pipeline():
    """Fused-pipeline two-view SSL augmentation matching :mod:`two_view` asymmetry."""
    import stable_pretraining.data.pipeline as T

    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    def branch(*, blur_p: float, solarize_p: float = 0.0) -> T.Compose:
        ops: list = [
            T.RandomResizedCrop((224, 224), scale=(0.08, 1.0)),
            T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
            T.Grayscale(p=0.2),
            T.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0), p=blur_p),
        ]
        if solarize_p > 0:
            ops.append(T.Solarize(threshold=0.5, p=solarize_p))
        ops.extend([T.Flip(p=0.5), T.Normalize(mean=mean, std=std)])
        return T.Compose(*ops)

    return T.MultiView([branch(blur_p=1.0), branch(blur_p=0.1, solarize_p=0.2)])


def plan_val_pipeline():
    """Validation resize, center crop, and ImageNet normalize for PlanLoader."""
    import stable_pretraining.data.pipeline as T

    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    return T.Compose(
        T.Resize((256, 256)),
        T.CenterCrop((224, 224)),
        T.Normalize(mean=mean, std=std),
    )
