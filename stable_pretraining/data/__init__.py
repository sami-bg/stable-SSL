"""Data module for stable-pretraining.

This module provides dataset utilities, data loading, transformations,
and other data-related functionality for the stable-pretraining framework.

The fused decode pipeline (``compile_pipeline``, ``explain``) is imported
eagerly. Dataset wrappers, the legacy torchvision and kornia transforms,
and the training loader are loaded on first use so importing the pipeline
does not pull the rest of the training stack.
"""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any

from .pipeline import FusionBreakWarning, compile_pipeline, explain

__all__ = [
    # Modules
    "dataset_stats",
    "static",  # Backward compatibility
    "transforms",
    "gpu_transforms",
    "sampler",
    "synthetic_data",
    # Core classes
    "DataModule",
    "Collator",
    # GPU-side transforms. ``MultiView`` here is the kornia view fan-out,
    # not the fused decode pipeline's ``pipeline.MultiView``.
    "ToDevice",
    "GPUCompose",
    "StackedMultiView",
    "MultiView",
    # Real data wrappers
    "Dataset",
    "FromTorchDataset",
    "HFDataset",
    "Subset",
    # Synthetic data generators
    "GMM",
    "MinariStepsDataset",
    "MinariEpisodeDataset",
    "swiss_roll",
    "generate_perlin_noise_2d",
    "perlin_noise_3d",
    # Noise models
    "Categorical",
    "ExponentialMixtureNoiseModel",
    "ExponentialNormalNoiseModel",
    # Samplers
    "SupervisedBatchSampler",
    "RepeatedRandomSampler",
    "RandomBatchSampler",
    # Utilities
    "fold_views",
    "random_split",
    "download",
    "bulk_download",
    "compile_pipeline",
    "explain",
    "FusionBreakWarning",
    "DataLoader",
    "auto_tune",
    "DatasetMixer",
    # Legacy compatibility
    "noise",
    "manifold",
]

# Lance readers need cv2 and lance. Leave them off the public list when
# those native libraries are not installed; requesting the name still
# attempts the import and reports the failure.
if (
    importlib.util.find_spec("cv2") is not None
    and importlib.util.find_spec("lance") is not None
):
    __all__.extend(
        [
            "LanceVideoSegments",
            "build_lance_video_dataset",
            "LanceImageDataset",
            "build_lance_image_dataset",
        ]
    )


_SUBMODULES = {
    "dataset_stats": "stable_pretraining.data.dataset_stats",
    "static": "stable_pretraining.data.dataset_stats",
    "transforms": "stable_pretraining.data.transforms",
    "gpu_transforms": "stable_pretraining.data.gpu_transforms",
    "sampler": "stable_pretraining.data.sampler",
    "synthetic_data": "stable_pretraining.data.synthetic_data",
    "noise": "stable_pretraining.data.synthetic_data",
    "manifold": "stable_pretraining.data.synthetic_data",
}

_ATTRS = {
    "Collator": ("stable_pretraining.data.collate", "Collator"),
    "Dataset": ("stable_pretraining.data.datasets", "Dataset"),
    "FromTorchDataset": ("stable_pretraining.data.datasets", "FromTorchDataset"),
    "HFDataset": ("stable_pretraining.data.datasets", "HFDataset"),
    "Subset": ("stable_pretraining.data.datasets", "Subset"),
    "GPUCompose": ("stable_pretraining.data.gpu_transforms", "GPUCompose"),
    "MultiView": ("stable_pretraining.data.gpu_transforms", "MultiView"),
    "StackedMultiView": ("stable_pretraining.data.gpu_transforms", "StackedMultiView"),
    "ToDevice": ("stable_pretraining.data.gpu_transforms", "ToDevice"),
    "bulk_download": ("stable_pretraining.data.download", "bulk_download"),
    "download": ("stable_pretraining.data.download", "download"),
    "DataModule": ("stable_pretraining.data.module", "DataModule"),
    "RandomBatchSampler": ("stable_pretraining.data.sampler", "RandomBatchSampler"),
    "RepeatedRandomSampler": (
        "stable_pretraining.data.sampler",
        "RepeatedRandomSampler",
    ),
    "SupervisedBatchSampler": (
        "stable_pretraining.data.sampler",
        "SupervisedBatchSampler",
    ),
    "Categorical": ("stable_pretraining.data.synthetic_data", "Categorical"),
    "ExponentialMixtureNoiseModel": (
        "stable_pretraining.data.synthetic_data",
        "ExponentialMixtureNoiseModel",
    ),
    "ExponentialNormalNoiseModel": (
        "stable_pretraining.data.synthetic_data",
        "ExponentialNormalNoiseModel",
    ),
    "GMM": ("stable_pretraining.data.synthetic_data", "GMM"),
    "MinariEpisodeDataset": (
        "stable_pretraining.data.synthetic_data",
        "MinariEpisodeDataset",
    ),
    "MinariStepsDataset": (
        "stable_pretraining.data.synthetic_data",
        "MinariStepsDataset",
    ),
    "generate_perlin_noise_2d": (
        "stable_pretraining.data.synthetic_data",
        "generate_perlin_noise_2d",
    ),
    "perlin_noise_3d": ("stable_pretraining.data.synthetic_data", "perlin_noise_3d"),
    "swiss_roll": ("stable_pretraining.data.synthetic_data", "swiss_roll"),
    "fold_views": ("stable_pretraining.data.utils", "fold_views"),
    "random_split": ("stable_pretraining.data.utils", "random_split"),
    "DataLoader": ("stable_pretraining.data.loader.engine", "PlanLoader"),
    "auto_tune": ("stable_pretraining.data.loader.tuning", "auto_tune"),
    "DatasetMixer": ("stable_pretraining.data.loader.mixing", "DatasetMixer"),
}

_LANCE = {
    "LanceVideoSegments": ("stable_pretraining.data.video", "LanceVideoSegments"),
    "build_lance_video_dataset": (
        "stable_pretraining.data.video",
        "build_lance_video_dataset",
    ),
    "LanceImageDataset": ("stable_pretraining.data.images", "LanceImageDataset"),
    "build_lance_image_dataset": (
        "stable_pretraining.data.images",
        "build_lance_image_dataset",
    ),
}


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        module = importlib.import_module(_SUBMODULES[name])
        globals()[name] = module
        return module
    spec = _ATTRS.get(name) or _LANCE.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(spec[0])
    value = getattr(module, spec[1])
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
