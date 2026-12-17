"""PlanLoader + stable_datasets wiring for Imagenette SSL benchmarks."""

from __future__ import annotations

from pathlib import Path

from stable_pretraining.data.loader import PlanLoader

from benchmarks.bench_helpers import LoaderDataModule
from benchmarks.imagenette import (
    imagenette_cache_root,
    open_imagenette_stable,
    plan_two_view_train_pipeline,
    plan_val_pipeline,
)


def make_imagenette_plan_datamodule(
    batch_size: int = 256,
    num_workers: int = 8,
    *,
    device: str = "cuda",
    data_root: Path | None = None,
    pin_memory: bool | None = None,
) -> LoaderDataModule:
    """``PlanLoader`` train/val loaders over materialized Imagenette row stores."""
    train_ds = open_imagenette_stable("train", data_root)
    val_ds = open_imagenette_stable("validation", data_root)

    train_loader = PlanLoader.from_dataset(
        train_ds,
        batch_size,
        transforms=plan_two_view_train_pipeline(),
        workers=num_workers,
        shuffle=True,
        device=device,
        drop_last=True,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    val_loader = PlanLoader.from_dataset(
        val_ds,
        batch_size,
        transforms=plan_val_pipeline(),
        workers=num_workers,
        shuffle=False,
        device=device,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    _ = imagenette_cache_root(data_root)
    return LoaderDataModule(train_loader, val_loader)
