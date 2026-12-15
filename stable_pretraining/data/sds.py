"""One-way imports from ``stable_datasets``.

Every name the fused loader reads from the dataset package is looked up here, so a contract change is one module.
Importing this module does not import ``stable_datasets``; each name is resolved on first use. The names are the
public surface: the package root, ``loading``, ``codecs``, ``codecs.registry``, ``storage``, ``storage.sources``,
``storage.series_pack`` and ``core.cache``.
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
        "CanvasPlan",
        "ClassBalanced",
        "DecodeBinding",
        "DecodePlan",
        "DecodeSession",
        "DecodedCanvas",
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
        "close_pools",
        "coerce_sampler",
        "collate_samples",
        "collate_values",
        "decode_batch",
        "decode_plan",
        "fetch",
        "fetch_mapped",
        "finish_deferred_h264",
        "reference_decode",
    ),
)
_bind(
    "stable_datasets.codecs",
    (
        "CanvasPlan",
        "Chunks",
        "Codec",
        "DCT_SCALE_DENOM",
        "DecodedCanvas",
        "GatherSpec",
        "H264",
        "JpegFrames",
        "MODE_COPY",
        "MODE_F32_NORM",
        "MODE_LUT",
        "Mp4Clips",
        "NVCOMP_ALGORITHMS",
        "RestartJpeg",
        "Units",
        "VolumeChunks",
        "_NVCOMP_ALGORITHMS",
        "chunk_boxes",
        "close_pools",
        "decompressor",
        "finish_deferred_h264",
        "gather",
        "get",
        "native",
        "nvcomp_alignment",
        "nvcomp_available",
        "nvcomp_codec",
        "nvcomp_decode",
        "nvcomp_decode_into",
        "select_dct_scales",
        "zstd_native",
    ),
)
_bind(
    "stable_datasets.codecs.gpu_jpeg",
    ("decode_canvas", "decode_canvas_np"),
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
_bind(
    "stable_datasets.storage",
    (
        "FAILED",
        "ErrorPolicy",
        "Formatter",
        "MiB",
        "ShardFile",
        "ShardResolver",
        "TarFormatError",
        "TarSample",
        "check_digest",
        "compression_of",
        "detect_format",
        "iter_members",
        "iter_tar_samples",
        "open_tar",
        "report",
        "split_name",
    ),
)
_bind(
    "stable_datasets.storage.series_pack",
    ("ReadStats", "SeriesPack", "series_pack"),
)
_bind("stable_datasets.core.cache", ("default_processed_cache_dir",))
# ``features`` is a public package attribute, not an importable submodule.
_FEATURE_EXPORTS = ("Array4D", "Volume")
# ``parquet_shards`` is the module itself.
_MODULES = {"parquet_shards": "stable_datasets.storage.parquet_shards"}
_UNSET = object()
_canvas_cls: Any = _UNSET


def __getattr__(name: str) -> Any:
    if name in _FEATURE_EXPORTS:
        import stable_datasets

        value = getattr(stable_datasets.features, name)
        globals()[name] = value
        return value
    module_name = _MODULES.get(name)
    if module_name is not None:
        value = importlib.import_module(module_name)
        globals()[name] = value
        return value
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(
            f"module {__name__!r} has no stable-datasets export {name!r}"
        )
    module_name, attr = spec
    module = importlib.import_module(module_name)
    value = getattr(module, attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS, *_FEATURE_EXPORTS, *_MODULES})


def is_decoded_canvas(value: Any) -> bool:
    """Whether ``value`` is a :class:`stable_datasets.codecs.DecodedCanvas`.

    Image and video decoders return that object. A tensor batch is not one. When the datasets package is not
    installed this is false, so view kernels still run on tensors.
    """
    global _canvas_cls
    if _canvas_cls is _UNSET:
        try:
            _canvas_cls = __getattr__("DecodedCanvas")
        except (ImportError, AttributeError):
            _canvas_cls = None
    return _canvas_cls is not None and isinstance(value, _canvas_cls)
