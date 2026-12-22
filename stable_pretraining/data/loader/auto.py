"""Loader-driven materialization: the layout a loader's pipeline wants, written once, on request.

    loader = PlanLoader.from_dataset(ds, 256, transforms=Compose(RandomResizedCrop(224), Flip()), workers=8)
    loader = loader.materialize("separate")        # a new store next to ds; ds is untouched; repeat calls are instant
    loader = loader.materialize("in_place")        # ds's own store is replaced (and ds now reads the new one)
    loader = PlanLoader.from_dataset(ds, 256, transforms=..., materialize="separate")      # the same, in one call
    loader = PlanLoader.from_dataset(ds, 256, transforms=..., materialize="lazy")          # separate, on first iteration

``mode`` is never defaulted: ``"separate"`` writes another store (``ds.materialize``: provenance and cache lookup, so a
second call is a no-op) and ``"in_place"`` replaces the store ``ds`` reads. ``"lazy"`` is ``"separate"`` deferred to the
first iteration. Nothing is written unless one of them is asked for. A second store is another full copy (about twice
the disk until the original is deleted); the first call re-encodes and later calls reuse it. The layout comes from
:func:`infer_storage`, which reads the loader's pipeline and the dataset:

- image: ``ResizedImageStorage()``, restart-coded JPEG that never downscales; a no-op when the images already are.
- video: ``VideoStorage(codec, short_edge)``, ``"jpeg"`` when a ``PatchMask`` or a clip ``stride > 1`` needs frames
  decoded alone, else ``"h264"``, ``short_edge`` from a leading ``Resize``; a no-op when the store's codec can serve the
  pipeline and its short edge is not below the one needed.
- volume: ``VolumeStorage(chunk)``, a chunk about half of a 3D crop and, under a 3D ``PatchMask``, aligned to its
  cubelets; a no-op when every volume already has it.
- anything else (audio, series, text): none, no layout makes them faster.

``overrides`` change only the fields they name on the inferred layout; ``storage=`` replaces it. A dataset that was never
built is written in one pass from the download (no raw copy); under several ranks rank 0 writes and the others wait
(``torch.distributed.barrier()`` when a process group exists, else the store's file lock) and then open the result.
"""

from __future__ import annotations

import dataclasses
import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger as logging

from stable_datasets.storage.base import Storage


MODES = ("separate", "in_place")


@dataclass(frozen=True)
class LoaderPlan:
    """What ``ds.loader(batch_size, **kwargs)`` will build: enough to infer a layout from, and to build the loader again
    over another dataset.
    """

    dataset: Any
    batch_size: int
    kwargs: dict = field(default_factory=dict)

    @property
    def transforms(self):
        return self.kwargs.get("transforms", self.dataset._transform)

    def build(self):
        """The loader over :attr:`dataset`."""
        from .engine import PlanLoader

        return PlanLoader.from_dataset(self.dataset, self.batch_size, **self.kwargs)

    def materialize(
        self, mode: str, *, into=None, storage: Storage | None = None, **overrides
    ) -> LoaderPlan:
        """This plan over the dataset materialized in ``mode`` (see the module docstring); ``self`` when nothing needs to
        be written.
        """
        check_mode(mode)
        if into is not None and mode != "separate":
            raise ValueError(
                'into= is where a separate dataset is written: it cannot be combined with mode="in_place" '
                "(which replaces the store of the dataset itself)"
            )
        if storage is not None and overrides:
            raise TypeError(
                "pass storage= (a whole layout) or overrides (fields of the inferred one), not both"
            )

        def work() -> LoaderPlan:
            moved = mode == "in_place" and _refresh(self.dataset)
            found = recommend(self, storage=storage, overrides=overrides)
            if found.storage is None:
                logging.info(f"materialize({mode!r}): nothing to do ({found.reason})")
                return dataclasses.replace(self) if moved else self
            if found.lossy:
                warnings.warn(found.reason, _warning(), stacklevel=4)
            return dataclasses.replace(
                self, dataset=_write(self.dataset, found.storage, mode, into)
            )

        return _coordinated(self, work)


class DeferredLoader:
    """The loader of a dataset whose store is not on disk yet. Building the real loader would build the store, so this
    waits: ``materialize(...)`` writes the layout straight from the download, and anything else (iterating, ``explain()``,
    ``len``, ...) builds the canonical store and the real loader and hands over to it.
    """

    def __init__(self, plan: LoaderPlan):
        self._plan = plan
        self._loader = None

    def _real(self):
        if self._loader is None:
            self._plan.dataset.download()
            self._loader = self._plan.build()
        return self._loader

    def materialize(self, mode, *, into=None, storage=None, **overrides):
        """See :meth:`PlanLoader.materialize`; here the dataset is written in one pass from the download."""
        if mode == "lazy":
            return LazyMaterializingLoader(self)
        if self._loader is not None:
            return self._loader.materialize(
                mode, into=into, storage=storage, **overrides
            )
        made = self._plan.materialize(mode, into=into, storage=storage, **overrides)
        return self if made is self._plan else made.build()

    def __getattr__(self, name: str):
        if name in ("_plan", "_loader"):
            raise AttributeError(name)
        return getattr(self._real(), name)

    def __iter__(self):
        return iter(self._real())

    def __len__(self) -> int:
        return len(self._real())

    def __enter__(self):
        return self._real().__enter__()

    def __exit__(self, *exc) -> None:
        self._real().__exit__(*exc)


@dataclass(frozen=True)
class Recommendation:
    """What :func:`infer_storage` found: ``storage`` is None when nothing needs writing (``reason`` says why);
    ``lossy`` marks a layout that re-encodes pixels (``reason`` then says what is lost).
    """

    storage: Storage | None
    reason: str
    lossy: bool = False


def check_mode(mode) -> None:
    if mode not in MODES:
        raise ValueError(
            f"materialize needs a mode, 'separate' (write another dataset) or 'in_place' (replace this dataset's "
            f"store), got {mode!r}"
        )


def check_flag(materialize) -> None:
    """``ds.loader(materialize=...)``: False, ``"separate"``, ``"in_place"``, or ``"lazy"``.

    ``True`` and ``"auto"`` are refused: they hide whether the current store is replaced. ``"lazy"`` is ``"separate"``
    deferred to the first iteration (a second copy on disk; the first iteration pays the re-encode).
    """
    if materialize is False or materialize in (*MODES, "lazy"):
        return
    raise ValueError(
        f"materialize={materialize!r} does not say whether the dataset is replaced or a new one is written: pass "
        "materialize='separate' (a separate dataset; ds is untouched), materialize='in_place' (ds's own store is "
        "replaced), or materialize='lazy' (the separate store, written on the first iteration), or leave it False. "
        "For a destination, a layout or overrides use "
        "ds.loader(...).materialize(mode, into=..., storage=..., **overrides)"
    )


def _warning():
    from stable_datasets.core.materialize import MaterializeWarning

    return MaterializeWarning


# -- inference ------------------------------------------------------------------------------------------------------


def plan_of(source) -> LoaderPlan:
    """The :class:`LoaderPlan` of a loader built by ``ds.loader(...)``, or a plan itself."""
    if isinstance(source, LoaderPlan):
        return source
    plan = getattr(source, "_plan", None)
    if plan is None:
        raise TypeError(
            "materialize and infer_storage need a loader built by ds.loader(...) (or a LoaderPlan); "
            f"got {type(source).__name__}"
        )
    return plan


def infer_storage(source, **overrides) -> Storage | None:
    """The layout that serves ``source``'s pipeline best (a loader from ``ds.loader(...)``, or its
    :class:`LoaderPlan`), with ``overrides`` replacing the fields they name; None when the dataset already has it or
    no layout would help. Nothing is read beyond a few rows, nothing is written.
    """
    return recommend(plan_of(source), overrides=overrides).storage


# Plain row JPEGs have no restart markers, so a codec session is never opened and decode stays ``none``: the whole
# image is read. Restart-coded JPEG is the layout that lets GPU decode and an overwriting PatchMask keep only the
# blocks they need. The warning names that fix; it does not write the copy.
_ROW_JPEG_CLIFF = (
    "plain JPEG rows decode the whole image (decode=none), so GPU decode and "
    "PatchMask cannot keep only the blocks they need"
)
_ROW_JPEG_FIX = (
    'loader.materialize("separate") writes a second restart-JPEG store '
    "(about 2x disk until the original is deleted; the first call re-encodes, "
    "later calls reuse it). "
    'loader.materialize("in_place") replaces this store (peak disk about 2x during the build). '
    'loader.materialize("lazy") writes the separate copy on the first iteration'
)
_ROW_JPEG_LAZY_FIX = (
    "materialize='lazy' writes a second restart-JPEG store on the first iteration "
    "(about 2x disk while both copies exist; that iteration pays the re-encode, "
    "later ones reuse the copy)"
)
ROW_JPEG_DECODE_NOTE = "none (full JPEG; plain rows have no restart markers)"


def row_jpeg_cliff(plan: LoaderPlan) -> bool:
    """True when this plan will full-decode plain row JPEGs under GPU decode or a sparse ``PatchMask``."""
    try:
        return _row_jpeg_cliff(plan)
    except Exception:
        return False


def _row_jpeg_cliff(plan: LoaderPlan) -> bool:
    ds = plan.dataset
    if _is_lazy_unbuilt(ds):
        return False
    storage = getattr(ds, "storage", None)
    if type(storage).__name__ != "RowStorage":
        return False
    if _modality(getattr(ds, "features", {}) or {}) != "image":
        return False
    names = _columns(ds.features, "Image")
    columns = plan.kwargs.get("columns")
    if columns is not None:
        chosen = set(columns)
        names = [name for name in names if name in chosen]
    if not names or len(ds) == 0:
        return False
    device = str(plan.kwargs.get("device") or "cpu").strip().lower()
    if not device.startswith("cuda"):
        from stable_pretraining.data.pipeline.ops.patch import PatchMask

        if not any(isinstance(node, PatchMask) for node in _nodes(plan.transforms)):
            return False
    return _non_jpeg(ds, names) == 0


def note_row_jpeg_cliff(plan: LoaderPlan | None, *, lazy: bool) -> None:
    """Record the plain-row JPEG fallback once per process. ``lazy`` names the cost of the opt-in copy."""
    if plan is None or not row_jpeg_cliff(plan):
        return
    from stable_pretraining.data.pipeline._fallbacks import warn_once

    warn_once(
        "row-jpeg-full-decode",
        _ROW_JPEG_CLIFF,
        fix=_ROW_JPEG_LAZY_FIX if lazy else _ROW_JPEG_FIX,
        stacklevel=3,
    )


def hint(source) -> str | None:
    """The one-line tip ``explain()`` prints when materializing would speed the loader up, else None."""
    try:
        plan = plan_of(source)
        if row_jpeg_cliff(plan):
            return f"tip: {_ROW_JPEG_CLIFF}. {_ROW_JPEG_FIX}."
        found = recommend(plan)
    except Exception:
        return None
    if found.storage is None:
        return None
    return (
        'tip: call loader.materialize("separate") or loader.materialize("in_place") to store '
        f"{found.reason} ({found.storage!r})"
    )


@dataclass(frozen=True)
class _LazyExplain:
    """``explain()`` before a lazy loader has written anything."""

    tip: str | None
    fallbacks: tuple = ()

    def __str__(self) -> str:
        lines = []
        if self.fallbacks:
            lines.append(
                f"fallbacks ({len(self.fallbacks)}): slower paths active in this process (PerformanceWarning)"
            )
            for key, message in self.fallbacks:
                lines.append(
                    f"  - [{key}] {message.removeprefix('stable_pretraining: ')}"
                )
        if self.tip is not None:
            lines.append(self.tip)
        return "\n".join(lines)


class LazyMaterializingLoader:
    """``materialize="lazy"``: the separate store is written on the first iteration, then this yields that loader.

    A dataset already on disk keeps both copies (about twice the disk) until the original is deleted, and the first
    iteration pays the re-encode. A dataset that was never built is written once from the download, with no raw copy.
    ``explain()`` does not write.
    """

    def __init__(self, inner):
        self._inner = inner
        self._fast = None
        plan = getattr(inner, "_plan", None)
        if plan is not None:
            note_row_jpeg_cliff(plan, lazy=True)

    def _open(self):
        if self._fast is None:
            self._fast = self._inner.materialize("separate")
        return self._fast

    def materialize(self, mode="separate", **kwargs):
        """Write now (``"separate"`` or ``"in_place"``), or return this loader when ``mode`` is ``"lazy"``."""
        if mode == "lazy":
            return self
        if self._fast is not None:
            return self._fast.materialize(mode, **kwargs)
        made = self._inner.materialize(mode, **kwargs)
        self._fast = made
        return made

    def explain(self, **kwargs):
        """The inner plan's report. An unbuilt dataset is not downloaded to produce it."""
        if self._fast is not None:
            return self._fast.explain(**kwargs)
        plan = getattr(self._inner, "_plan", None)
        if isinstance(self._inner, DeferredLoader) and self._inner._loader is None:
            if plan is not None:
                note_row_jpeg_cliff(plan, lazy=True)
            pending = (
                "materialize='lazy' writes that store on the first iteration, from the download "
                "(no raw copy, and nothing is written until then)"
            )
            tip = hint(plan) if plan is not None else None
            tip = f"{tip}. {pending}" if tip else f"tip: {pending}"
            from stable_pretraining.data.pipeline._fallbacks import active_fallbacks

            return _LazyExplain(tip, tuple(active_fallbacks().items()))
        if plan is not None:
            note_row_jpeg_cliff(plan, lazy=True)
        report = self._inner.explain(**kwargs)
        if plan is not None and row_jpeg_cliff(plan):
            return dataclasses.replace(
                report, tip=f"tip: {_ROW_JPEG_CLIFF}. {_ROW_JPEG_LAZY_FIX}."
            )
        return report

    def __iter__(self):
        return iter(self._open())

    def __len__(self) -> int:
        # An unbuilt dataset has no length until a store exists. Write the inferred one, not the raw layout.
        if (
            self._fast is None
            and isinstance(self._inner, DeferredLoader)
            and self._inner._loader is None
        ):
            return len(self._open())
        return len(self._fast if self._fast is not None else self._inner)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        target = self._fast if self._fast is not None else self._inner
        close = getattr(type(target), "__exit__", None)
        if close is None:
            return None
        return close(target, *exc)

    def __getattr__(self, name):
        target = self._fast if self._fast is not None else self._inner
        return getattr(target, name)


def recommend(
    plan: LoaderPlan, *, storage: Storage | None = None, overrides: dict | None = None
) -> Recommendation:
    ds = plan.dataset
    features = ds.features
    modality = _modality(features)
    if modality is None:
        if storage is not None:
            return Recommendation(storage, "the layout asked for")
        if overrides:
            raise ValueError(
                f"no column of this dataset has a layout to override ({overrides}); columns: {list(features)}"
            )
        return Recommendation(
            None,
            "no image, video or volume column: no layout makes this dataset faster",
        )
    wanted = {"image": _image, "video": _video, "volume": _volume}[modality](plan)
    if storage is None:
        base = wanted.storage
        if overrides:
            base = base or _default(modality, ds)
            try:
                base = dataclasses.replace(base, **overrides)
            except TypeError as error:
                fields = [f.name for f in dataclasses.fields(base)]
                raise ValueError(
                    f"unknown override {sorted(overrides)} for {type(base).__name__}: {fields}"
                ) from error
        storage = base
    if storage is None:
        return wanted
    if _holds(ds, storage):
        return Recommendation(None, "the store already has this layout")
    return Recommendation(
        storage, wanted.reason, wanted.lossy if wanted.storage == storage else False
    )


def _modality(features) -> str | None:
    from stable_datasets.core.features.image import Image
    from stable_datasets.core.features.video import Video
    from stable_datasets.core.features.volume import Volume

    for kind, name in ((Video, "video"), (Volume, "volume"), (Image, "image")):
        if any(isinstance(f, kind) for f in features.values()):
            return name
    return None


def _default(modality: str, ds) -> Storage:
    from stable_datasets.storage.resized import ResizedImageStorage
    from stable_datasets.storage.video import VideoStorage
    from stable_datasets.storage.volume import VolumeStorage

    return {
        "image": ResizedImageStorage,
        "video": VideoStorage,
        "volume": VolumeStorage,
    }[modality]()


def _nodes(chain) -> list:
    from stable_pretraining.data.pipeline.node import Node, node_of, walk

    root = node_of(chain)
    return list(walk(root)) if isinstance(root, Node) else []


def _image(plan: LoaderPlan) -> Recommendation:
    from stable_datasets.storage.resized import ResizedImageStorage

    ds = plan.dataset
    columns = plan.kwargs.get("columns")
    images = _columns(ds.features, "Image")
    if columns is not None and not set(columns) & set(images):
        return Recommendation(None, "the loader reads no image column")
    layout = ResizedImageStorage()
    why = "images as restart-coded JPEG (decoded by the fast path, partial decodes of crops; no pixel is changed)"
    if _is_lazy_unbuilt(ds):
        return Recommendation(layout, why)
    if type(ds.storage) is ResizedImageStorage and ds.storage.restart_interval == 1:
        return Recommendation(None, "the images are already restart-coded JPEG")
    if type(ds.storage).__name__ not in ("RowStorage", "ResizedImageStorage"):
        return Recommendation(
            None, f"{type(ds.storage).__name__} has its own image reader"
        )
    other = _non_jpeg(ds, images)
    if other:
        return Recommendation(
            layout,
            f"{other} of the sampled images are not baseline JPEG, so they are re-encoded as JPEG (quality 90: lossy)",
            lossy=True,
        )
    return Recommendation(layout, why)


def _video(plan: LoaderPlan) -> Recommendation:
    from stable_datasets.storage.video import VideoStorage
    from stable_pretraining.data.pipeline import (
        CenterCrop,
        PatchMask,
        RandomCrop,
        RandomResizedCrop,
        Resize,
    )

    ds = plan.dataset
    windows = plan.kwargs.get("windows")
    raw_stride = windows.stride if windows is not None else plan.kwargs.get("stride", 1)
    stride = 1 if raw_stride is None else int(raw_stride)
    nodes = _nodes(plan.transforms)
    sparse = any(isinstance(n, PatchMask) and n.overwrites for n in nodes)
    codec = "jpeg" if sparse or stride > 1 else "h264"
    short_edge = None
    first = next(
        (
            n
            for n in nodes
            if isinstance(n, Resize | RandomResizedCrop | RandomCrop | CenterCrop)
        ),
        None,
    )
    if isinstance(first, Resize):
        size = (first.size,) if isinstance(first.size, int) else first.size
        short_edge = int(min(size))
    layout = VideoStorage(codec=codec, short_edge_px=short_edge)
    needs = (
        "a PatchMask decodes only the blocks it keeps"
        if sparse
        else f"clips at stride {stride} need any frame"
    )
    why = (
        f"videos as {codec}" + ("" if short_edge is None else f" at a {short_edge}px short edge")
        + (f" ({needs})" if codec == "jpeg" else " (dense fixed-stride clips)")
    )  # fmt: skip
    current = VideoStorage.from_features(ds.features)
    if current is not None:
        if codec == "jpeg" and current.codec != "jpeg":
            raise ValueError(
                f"the dataset is stored as {current.codec} video, which cannot serve this pipeline ({needs}); a video "
                "store cannot be re-written: load the dataset again with storage=VideoStorage(codec='jpeg')"
            )
        if (
            short_edge is None
            or current.short_edge_px is None
            or current.short_edge_px >= short_edge
        ):
            return Recommendation(None, "the video store already serves this pipeline")
    return Recommendation(layout, why, lossy=False)


def _crop_size(chain) -> tuple[int, ...] | None:
    """The spatial size of a 3D ``RandomCrop`` in ``chain``, if it has one."""
    from stable_pretraining.data.pipeline.ops.spatial import RandomCrop

    for node in _nodes(chain):
        if not isinstance(node, RandomCrop):
            continue
        size = node.size
        dims = (int(size),) if isinstance(size, int) else tuple(int(s) for s in size)
        if len(dims) == 3:
            return dims
    return None


def _volume(plan: LoaderPlan) -> Recommendation:
    from stable_datasets.loading import Foreground as DatasetForeground
    from stable_datasets.storage.volume import VolumeStorage
    from stable_pretraining.data.loader.sampling import Foreground as LoaderForeground
    from stable_pretraining.data.pipeline import PatchMask

    sampler = plan.kwargs.get("sampler")
    crop = _crop_size(plan.transforms)
    if (
        crop is None
        and isinstance(sampler, (DatasetForeground, LoaderForeground))
        and sampler.size is not None
    ):
        crop = tuple(int(s) for s in sampler.size)
    mask = next(
        (
            n
            for n in _nodes(plan.transforms)
            if isinstance(n, PatchMask) and n.ndim == 3 and n.overwrites
        ),
        None,
    )
    patch = None if mask is None else tuple(int(p) for p in mask._patch_shape())
    if crop is None and patch is None:
        return Recommendation(
            None, "no 3D crop: whole volumes are read, whatever their chunks"
        )
    if crop is not None:
        chunk = tuple(max(8, 1 << (max(int(c) // 2, 1).bit_length() - 1)) for c in crop)
        why = f"volumes in {chunk} chunks (a {tuple(crop)} crop then reads at most a few of them)"
    else:
        chunk = tuple(min(max(p, -(-8 // p) * p), 64) for p in patch)
        why = f"volumes in {{chunk}} chunks (a PatchMask of {patch} cubelets then reads only the chunks it keeps)"
    if patch is not None:
        chunk = tuple(_align_chunk(c, p) for c, p in zip(chunk, patch))
        if crop is not None:
            why += f", aligned to the {patch} cubelets of the PatchMask"
    return Recommendation(
        VolumeStorage(chunk=chunk), why.replace("{chunk}", str(chunk))
    )


def _align_chunk(chunk: int, patch: int) -> int:
    """``chunk`` moved to a size whose chunk grid and the patch grid share every boundary (one divides the other), so a
    kept patch touches whole chunks only; a patch with no divisor of at least 8 is given a chunk of its own size.
    """
    if chunk % patch == 0 or patch % chunk == 0:
        return chunk
    if chunk > patch:
        return chunk // patch * patch
    fit = next((d for d in range(chunk, 0, -1) if patch % d == 0), 1)
    return fit if fit >= 8 else patch


def _columns(features, kind: str) -> list[str]:
    return [name for name, f in features.items() if type(f).__name__ == kind]


def _is_lazy_unbuilt(ds) -> bool:
    return getattr(ds, "_binding", None) is not None and not ds.is_built


def _non_jpeg(ds, columns, sample: int = 8) -> int:
    """How many of the first rows' images in ``columns`` are not baseline JPEG."""
    import numpy as np

    from stable_datasets.codecs.jpeg_header import jpeg_header

    n = min(sample, len(ds))
    if n == 0:
        return 0
    rows = ds._backend.take(np.arange(n) if ds._indices is None else ds._indices[:n])
    count = 0
    for name in columns:
        for value in rows[name]:
            header = (
                jpeg_header(value)
                if isinstance(value, bytes | bytearray | memoryview)
                else None
            )
            count += header is None or not header.plain_rgb
    return count


def _holds(ds, storage: Storage) -> bool:
    """Whether ``ds``'s store already has what ``storage`` asks for (compared on the options ``storage`` sets)."""
    if _is_lazy_unbuilt(ds):
        return _declared(ds, storage)
    try:
        wanted = storage.spec(ds.features)
    except (AttributeError, NotImplementedError):
        return False
    have = _current_spec(ds, storage)
    return have is not None and all(
        _norm(have.get(name, {}).get(k)) == _norm(v)
        for name, opts in wanted.items()
        for k, v in opts.items()
    )


def _declared(ds, storage: Storage) -> bool:
    """A dataset that is not built yet holds what its declared features say (volumes: their chunk and compression)."""
    from stable_datasets.storage.volume import VolumeStorage

    if not isinstance(storage, VolumeStorage):
        return False
    have = {
        name: _feature_options(ds.features[name]) for name in storage.spec(ds.features)
    }
    return all(
        _norm(have[name].get(k)) == _norm(v)
        for name, opts in storage.spec(ds.features).items()
        for k, v in opts.items()
    )


def _feature_options(f) -> dict:
    return {
        k: getattr(f, k, None)
        for k in ("chunk", "compression", "level", "spacing", "dtype")
    }


def _current_spec(ds, storage: Storage) -> dict | None:
    from stable_datasets.storage.resized import ResizedImageStorage
    from stable_datasets.storage.video import VideoStorage
    from stable_datasets.storage.volume import VolumeStorage

    if isinstance(storage, ResizedImageStorage):
        return (
            ds.storage.spec(ds.features)
            if type(ds.storage) is ResizedImageStorage
            else None
        )
    if isinstance(storage, VideoStorage):
        current = VideoStorage.from_features(ds.features)
        return None if current is None else current.spec(ds.features)
    if isinstance(storage, VolumeStorage):
        return {
            name: _feature_options(ds.features[name])
            for name in storage.spec(ds.features)
        }
    return None


def _norm(value):
    if isinstance(value, list | tuple):
        return tuple(_norm(v) for v in value)
    return value


# -- writing --------------------------------------------------------------------------------------------------------


def _write(ds, storage: Storage, mode: str, into) -> Any:
    """``ds`` (``mode="in_place"``, now reading the new store) or a new dataset (``"separate"``) holding ``storage``."""
    if mode == "separate":
        return _separate(ds, storage, into)
    return _in_place(ds, storage)


def _separate(ds, storage: Storage, into):
    recipe, split = _recipe_of(ds)
    if recipe is not None:
        logging.info(
            "materialize('separate'): converting straight from the download, no raw copy is written"
        )
        made = recipe.materialize(
            split, storage.spec(ds.features), path=None if into is None else Path(into)
        )
    else:
        made = ds.materialize(storage=storage, path=into)
    return made._derive(
        _transform=ds._transform,
        _format_type=ds._format_type,
        _decode_images=ds._decode_images,
        _video_decode_config=ds._video_decode_config,
    )


def _recipe_of(ds):
    """``(recipe, split)`` of a dataset whose canonical store is not on disk, else ``(None, None)``."""
    binding = getattr(ds, "_binding", None)
    if binding is None or "_backend" in ds.__dict__ or binding.built:
        return None, None
    return binding.recipe, binding.split


def _refresh(ds) -> bool:
    """Reopen a store another rank replaced in place since this dataset opened it; whether it was reopened."""
    from stable_datasets.core.materialize import (
        open_store,
        read_provenance,
        store_features,
    )

    if getattr(ds, "_binding", None) is not None and "_backend" not in ds.__dict__:
        return False
    cache = None if ds._cache_dir is None else Path(ds._cache_dir)
    doc = (
        None
        if cache is None or not (cache / "_metadata.json").exists()
        else read_provenance(cache)
    )
    if doc is None or not doc.get("in_place") or ds._indices is not None:
        return False
    import lance

    pinned = getattr(ds._backend, "_version", None)
    if pinned is None or lance.dataset(str(cache)).version == pinned:
        return False
    ds._adopt(open_store(cache, store_features(ds.features, doc), ds.info))
    return True


def _in_place(ds, storage: Storage):
    from stable_datasets.core.cache import _writer_lock
    from stable_datasets.core.materialize import (
        MATERIALIZE_FILE,
        _publish,
        _spec_json,
        materialize_dataset,
        open_store,
        read_provenance,
        resolve_spec,
        store_features,
    )

    recipe, split = _recipe_of(ds)
    spec = storage.spec(ds.features)
    if recipe is not None:
        local = recipe.local_dir(split)
        if local is None:
            raise ValueError(
                'mode="in_place" needs a store on local disk: this one is remote; use mode="separate"'
            )
        logging.info(
            f"materialize('in_place'): building {local} directly in the new layout (no raw copy)"
        )
        ds._adopt(recipe.materialize(split, spec, path=local, in_place=True))
        return ds
    if ds._indices is not None:
        raise ValueError(
            'mode="in_place" replaces the whole store, not a selection of its rows: use mode="separate"'
        )
    cache = None if ds._cache_dir is None else Path(ds._cache_dir)
    if cache is None or not (cache / "_metadata.json").exists():
        raise ValueError(
            'mode="in_place" needs a dataset read from a store on local disk: use mode="separate"'
        )

    def finished() -> bool:
        doc = read_provenance(cache)
        if doc is None or doc["spec"] != _spec_json(resolve_spec(ds.features, spec)):
            return False
        ds._adopt(open_store(cache, store_features(ds.features, doc), ds.info))
        return True

    with _writer_lock(cache):
        if finished():
            return ds
    if _lossless_restart(ds, storage):
        logging.info(
            f"materialize('in_place'): re-coding the JPEGs of {cache} fragment by fragment (lossless)"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", _warning())
            from stable_datasets.core.reencode import reencode_dataset

            ds._adopt(reencode_dataset(ds, spec))
        return ds
    with _writer_lock(cache):
        if finished():
            return ds
        staged = cache.with_name(cache.name + ".inplace")
        logging.info(
            f"materialize('in_place'): converting {cache} into {staged}, then swapping it in "
            f"(the old store is deleted once the new one is complete)"
        )
        new = materialize_dataset(ds, staged, spec, overwrite=True, in_place=True)
        _publish(staged, cache)
        Path(f"{staged}.lock").unlink(missing_ok=True)
        assert (cache / MATERIALIZE_FILE).exists()
        ds._adopt(open_store(cache, new.features, ds.info))
    return ds


def _lossless_restart(ds, storage: Storage) -> bool:
    """Whether an in-place re-code can do it: JPEGs re-coded with restart markers, no resize and no quality change, in a
    row store whose schema stays.
    """
    from stable_datasets.storage.resized import ResizedImageStorage
    from stable_datasets.storage.rows import RowStorage

    return (
        isinstance(storage, ResizedImageStorage)
        and storage.max_side is None
        and storage.max_size is None
        and storage.quality is None
        and type(ds.storage) in (RowStorage, ResizedImageStorage)
        and _non_jpeg(ds, _columns(ds.features, "Image")) == 0
    )


# -- ranks ----------------------------------------------------------------------------------------------------------


def rank_world(
    kwargs: dict | None = None,
) -> tuple[int, int, Callable[[], None] | None]:
    """``(rank, world_size, barrier)`` of this process: the loader's ``rank`` / ``world_size`` when given, else the
    initialized ``torch.distributed`` group, else the ``RANK`` / ``WORLD_SIZE`` of the launcher; ``barrier`` is None when
    no process group exists (the store's file lock then serializes the ranks).
    """
    kwargs = kwargs or {}
    barrier = None
    rank, world = None, None
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            rank, world, barrier = dist.get_rank(), dist.get_world_size(), dist.barrier
    except ImportError:
        pass
    if rank is None:
        rank, world = (
            int(os.environ.get("RANK", 0)),
            int(os.environ.get("WORLD_SIZE", 1)),
        )
    rank = kwargs.get("rank") if kwargs.get("rank") is not None else rank
    world = kwargs.get("world_size") if kwargs.get("world_size") is not None else world
    return int(rank), int(world), barrier


def _coordinated(plan: LoaderPlan, work: Callable[[], Any]):
    """``work()`` once per job: with several ranks, rank 0 runs it and the others wait for it (a barrier, or the file lock
    ``work`` takes) and then run it again, which finds the finished store and only opens it.
    """
    rank, world, barrier = rank_world(plan.kwargs)
    if world <= 1 or barrier is None:
        return work()
    if rank == 0:
        try:
            return work()
        finally:
            barrier()
    barrier()
    return work()
