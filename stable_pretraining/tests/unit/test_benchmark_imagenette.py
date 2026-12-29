"""Benchmark Imagenette row-store helpers without downloading the tarball."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.bench_helpers import batch_image_counts, transfer_batch_tensors  # noqa: E402
from benchmarks.imagenette import _write_split_row_store, open_imagenette_stable  # noqa: E402


def _fake_imagenette_tree(root: Path) -> Path:
    train = root / "imagenette2-320" / "train" / "n01440764"
    train.mkdir(parents=True)
    try:
        from PIL import Image

        Image.new("RGB", (64, 64), color=(1, 2, 3)).save(train / "a.jpeg")
        Image.new("RGB", (64, 64), color=(4, 5, 6)).save(train / "b.jpeg")
    except ImportError:
        train.joinpath("a.jpeg").write_bytes(b"\xff\xd8\xff\xd9")
        train.joinpath("b.jpeg").write_bytes(b"\xff\xd8\xff\xd9")
    (root / ".extracted").write_text("ok")
    return root / "imagenette2-320"


def test_imagenette_row_store_and_batch_helpers(tmp_path):
    extracted = _fake_imagenette_tree(tmp_path)
    store_dir = tmp_path / "rowstore" / "train"
    _write_split_row_store("train", extracted, store_dir)
    ds = open_imagenette_stable("train", data_root=tmp_path)
    assert len(ds) == 2

    batch = {
        "views": [
            {"image": torch.zeros(4, 3, 8, 8)},
            {"image": torch.zeros(4, 3, 8, 8)},
        ]
    }
    unique, total = batch_image_counts(batch, expected_views=2)
    assert unique == 4 and total == 8
    transfer_batch_tensors(batch, "cpu", expected_views=2)
