"""Attach ``PlanLoader.from_dataset`` as ``StableDataset.loader`` when ``stable_datasets`` is installed."""

from __future__ import annotations

from typing import Any


def install_stable_dataset_loader() -> None:
    try:
        from stable_datasets import StableDataset
    except ImportError:
        return
    if getattr(StableDataset, "_spt_plan_loader_api", False):
        return

    def loader(self: Any, batch_size: int, /, **kwargs: Any):
        from .engine import PlanLoader

        return PlanLoader.from_dataset(self, batch_size, **kwargs)

    StableDataset.loader = loader  # type: ignore[attr-defined]
    StableDataset._spt_plan_loader_api = True