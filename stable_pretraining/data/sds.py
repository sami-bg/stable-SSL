"""One-way imports from ``stable_datasets``.

Every name the fused loader reads from the dataset package is looked up here, so a contract change is one module.
Importing this module does not import ``stable_datasets``; each name is resolved on first use. The names are the
public surface: the package root, ``loading``, ``codecs``, ``codecs.registry`` and ``storage.sources``.
"""

from __future__ import annotations

import importlib
from typing import Any


_EXPORTS: dict[str, tuple[str, str]] = {}


def _bind(module: str, names: tuple[str, ...]) -> None:
    for name in names:
        _EXPORTS[name] = (module, name)


_bind(
    "stable_datasets",
    (
        "Array3D",
        "Audio",
        "ClassLabel",
        "ClipWindows",
        "DecodeLoader",
        "Features",
        "Image",
        "Mask",
        "MaterializeWarning",
        "PerformanceWarning",
        "ResizedImageStorage",
        "RowStorage",
        "Sequence",
        "Series",
        "StableDataset",
        "Storage",
        "Text",
        "TileStorage",
        "Tokens",
        "Value",
        "Video",
        "VideoStorage",
        "VolumeStorage",
        "load_dataset",
        "write_lance",
    ),
)
_bind(
    "stable_datasets.loading",
    (
        "ClassBalanced",
        "DecodeBinding",
        "DecodePlan",
        "DecodeSession",
        "EpochSampler",
        "Foreground",
        "MappedBytes",
        "Records",
        "RegionBoxes",
        "Sampler",
        "SamplingIndex",
        "Tissue",
        "Uniform",
        "Weighted",
        "coerce_sampler",
        "collate_samples",
        "collate_values",
        "decode_batch",
        "decode_plan",
        "fetch",
        "fetch_mapped",
        "reference_decode",
    ),
)
_bind(
    "stable_datasets.codecs",
    (
        "Chunks",
        "Codec",
        "DCT_SCALE_DENOM",
        "H264",
        "JpegFrames",
        "Mp4Clips",
        "RestartJpeg",
        "Units",
        "VolumeChunks",
        "get",
        "select_dct_scales",
    ),
)
_bind(
    "stable_datasets.codecs.registry",
    (
        "codec_signature",
        "cuda_available",
        "cuda_triton_available",
        "ensure_decode_paths",
        "list_decode",
        "lookup_decode",
        "normalize_device",
        "register_decode",
        "select_decode",
    ),
)
_bind(
    "stable_datasets.storage.sources",
    (
        "ByteSource",
        "CacheStats",
        "CachedSource",
        "Coalesced",
        "SourceStats",
        "coalesce",
        "open_source",
    ),
)
_bind("stable_datasets.features", ("Array4D", "Volume"))


def __getattr__(name: str) -> Any:
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no stable-datasets export {name!r}")
    module_name, attr = spec
    module = importlib.import_module(module_name)
    value = getattr(module, attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS})


def is_decoded_canvas(value: Any) -> bool:
    """Whether ``value`` is a decode canvas.

    The dataset package returns this object from its image and video decoders and does not export the class. A canvas
    carries ``canvas``, ``origins``, ``boxes``, ``channels``, ``dct_scales``, ``full_shapes`` and
    ``scaled_origin_in_base``. A tensor batch has none of those.
    """
    needed = ("canvas", "origins", "boxes", "channels", "dct_scales", "full_shapes", "scaled_origin_in_base")
    return all(hasattr(value, name) for name in needed)
