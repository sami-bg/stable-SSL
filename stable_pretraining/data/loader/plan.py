"""Plans: a batch of samples turned into the exact byte ranges it needs, before any byte is read.

    planner = Planner(codec, records, chain, index=SamplingIndex.whole(n), sampler=Uniform())
    plan = planner.plan(rng, batch_size)       # rows, drawn params, boxes, units, coalesced reads: arrays only
    pixels = fetch_and_decode(plan, planner, source)    # the reference execution

The steps: the sampler picks sampling-index rows (a record and a box of it); the chain draws its parameters inside
each box and names the region it reads; the codec names the units of the record that cover the region and their
byte ranges; ranges of one file close together are merged into one read.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from stable_datasets.codecs import Units
from stable_datasets.codecs.registry import (
    codec_signature,
    ensure_decode_paths,
    lookup_decode,
)
from stable_datasets.loading import (
    DecodeBinding,
    Records,
    decode_batch,
    decode_plan,
    fetch,
)
from stable_datasets.loading import MappedBytes as MappedBytes
from stable_datasets.loading import fetch_mapped as fetch_mapped
from stable_datasets.storage.sources import Coalesced
from ..pipeline.canvas import is_decoded_canvas
from ..pipeline import Compose, MultiView, Op, RandomApply, RandomChoice, Regions
from ..pipeline.compiler import CompiledPipeline
from ..pipeline.node import Combinator
from ._rng import draw_params
from .sampling import ClipWindows, Sampler, SamplingIndex, Uniform


def _chain_draw(chain: Any, rng: Any, shapes: np.ndarray) -> Any:
    if chain is None or (isinstance(chain, Compose) and len(chain) == 0):
        return []
    params = draw_params(rng, chain.draw, shapes)
    if isinstance(params, dict) and "_in" not in params:
        params["_in"] = shapes
    return params


def _chain_regions(chain: Any, params: Any, shapes: np.ndarray) -> Regions:
    if chain is None or (isinstance(chain, Compose) and len(chain) == 0):
        return Regions.full(shapes)
    if isinstance(chain, CompiledPipeline):
        return _chain_regions(chain.transform, params, shapes)
    if isinstance(chain, Compose) and len(chain.sources) > 1:
        return _paired_regions(chain, params, shapes)
    if isinstance(chain, Combinator):
        return chain.regions(params, shapes=shapes)
    if isinstance(chain, Op):
        out_s = np.asarray(chain.out_shape(params, shapes), dtype=np.int64)
        return chain.regions(params, Regions.full(out_s), shapes)
    # Fallback for custom chain objects implementing .region(params)
    return Regions.from_boxes(chain.region(params))


def _paired_regions(chain: Compose, params: Any, shapes: np.ndarray) -> Regions:
    """The regions every aligned array of a multi-source chain needs: one codec fetches them all by the same plan, so
    an array a sparse mask never reads (an image and its segmentation) still gets the chunks the others do not.
    """
    per = [chain.regions(params, shapes=shapes, source=s) for s in chain.sources]
    first = per[0]
    if all(
        r.kind == first.kind and np.array_equal(r.boxes, first.boxes) for r in per[1:]
    ):
        return first
    return Regions.union(per)


def _find_tubelet(chain: Any, params: Any):
    from ..pipeline import PatchMask

    if isinstance(chain, CompiledPipeline):
        return _find_tubelet(chain.transform, params)
    if isinstance(chain, PatchMask):
        return (chain, params) if chain.is_tubelet and chain.overwrites else None
    if isinstance(chain, Compose):
        for op, p in zip(chain.ops, params):
            if isinstance(op, PatchMask) and op.is_tubelet and op.overwrites:
                return op, p
    return None


def _frame_positions(chain: Any, frames: int) -> np.ndarray | None:
    """The positions inside a clip window of ``frames`` frames the chain keeps, else ``None`` (decode every frame).

    A ``MultiView`` unions each branch's ``UniformTemporalSubsample`` indices. A clip shorter than ``num_frames``
    repeats frames, so every frame of the window is needed and there is no pushdown.
    """
    from ..pipeline.ops.temporal import frame_positions

    return frame_positions(chain, frames)


def _lift_clip(spatial: Regions, clip: np.ndarray, tubelet) -> Regions:
    """Spatial ``Regions`` of each clip as (frame, y, x) ``Regions`` of its video: the boxes on every frame of the
    clip, or, when ``spatial`` is exactly the footprints of a tubelet ``PatchMask``'s kept tubelets, each footprint
    only on the frames of its tubelet. A clip of consecutive frames is one box per footprint spanning them all.
    """
    n, frames = clip.shape
    counts = spatial.counts()
    box, sid = spatial.boxes, spatial.sample_ids()
    if tubelet is not None and len(box) and np.all(counts == tubelet[0].shape[1]):
        idx, tt, grid = tubelet
        group = (idx // (int(grid[0]) * int(grid[1]))).reshape(-1)
        at = (group[:, None] * tt + np.arange(tt)[None, :]).reshape(-1)
        rep = np.repeat(np.arange(len(box)), tt)
        f = clip[sid[rep], at]
        out_counts = counts * tt
    elif len(box) and bool(np.all(np.diff(clip, axis=1) == 1)):
        lo, hi = clip[sid, 0], clip[sid, -1] + 1
        b = np.stack([lo, box[:, 0], box[:, 1], hi, box[:, 2], box[:, 3]], 1)
        return Regions(b, spatial.offsets, kind="union")
    else:
        rep = np.repeat(np.arange(len(box)), frames)
        f = clip[sid[rep], np.tile(np.arange(frames), len(box))]
        out_counts = counts * frames
    b = box[rep]
    b = (
        np.stack([f, b[:, 0], b[:, 1], f + 1, b[:, 2], b[:, 3]], 1)
        if len(f)
        else np.zeros((0, 6), np.int64)
    )
    return Regions(b, np.concatenate([[0], np.cumsum(out_counts)]), kind="union")


def _chain_apply(chain: Any, x: Any, params: Any, i: int, origin: np.ndarray) -> Any:
    if chain is None or (isinstance(chain, Compose) and len(chain) == 0):
        return x
    if isinstance(chain, CompiledPipeline):
        chain = chain.transform
    if isinstance(x, Mapping) and isinstance(chain, Op):
        # Op.apply reads a tensor. The dict is the sample, so extra outputs (mask_visible) and a
        # renamed target are written by apply_sample. The origin stays the array of that column.
        sample_origin = origin
        if isinstance(origin, Mapping):
            src = chain.sources[0] if chain.sources else None
            sample_origin = None if src is None else origin.get(src)
        return chain.apply_sample(x, params, i, origin=sample_origin)
    if isinstance(x, Mapping) and not isinstance(origin, Mapping):
        origin = dict.fromkeys(x, origin)
    return chain.apply(x, params, i, origin=origin)


def _rescale_node_params(
    node: Any, params: Any, scales: np.ndarray, scaled_shapes: np.ndarray
) -> Any:
    """Rescale drawn transform params for the leading pre-resize segment when decoding at reduced DCT scale."""
    from ..pipeline import CenterCrop, RandomCrop, RandomResizedCrop, Resize

    if node is None or params is None:
        return params
    if isinstance(node, CompiledPipeline):
        return _rescale_node_params(node.transform, params, scales, scaled_shapes)

    if isinstance(node, Compose):
        out = list(params)
        for idx, (op, p) in enumerate(zip(node.ops, params)):
            if isinstance(op, RandomResizedCrop):
                out[idx] = _rescale_node_params(op, p, scales, scaled_shapes)
                break
            if isinstance(op, Resize):
                if isinstance(p, dict) and "_in" in p:
                    p2 = dict(p)
                    p2["_in"] = scaled_shapes.copy()
                    out[idx] = p2
                break
            if isinstance(op, MultiView):
                out[idx] = _rescale_node_params(op, p, scales, scaled_shapes)
                break
            if isinstance(op, (RandomCrop, CenterCrop)):
                out[idx] = _rescale_node_params(op, p, scales, scaled_shapes)
                break
            if isinstance(op, (RandomApply, RandomChoice)):
                out[idx] = _rescale_node_params(op, p, scales, scaled_shapes)
                continue
            if isinstance(p, dict) and "_in" in p:
                p2 = dict(p)
                p2["_in"] = scaled_shapes.copy()
                out[idx] = p2
        return out

    if isinstance(node, MultiView):
        p2 = dict(params)
        p2["branches"] = [
            _rescale_node_params(br, bp, scales, scaled_shapes)
            for br, bp in zip(node.branches, params["branches"])
        ]
        if "_in" in p2:
            p2["_in"] = scaled_shapes.copy()
        return p2

    if isinstance(node, RandomApply):
        p2 = dict(params)
        p2["inner"] = _rescale_node_params(
            node.op, params["inner"], scales, scaled_shapes
        )
        if "_in" in p2:
            p2["_in"] = scaled_shapes.copy()
        return p2

    if isinstance(node, RandomChoice):
        p2 = dict(params)
        p2["inner"] = [
            _rescale_node_params(sub, sp, scales, scaled_shapes)
            for sub, sp in zip(node.ops, params["inner"])
        ]
        if "_in" in p2:
            p2["_in"] = scaled_shapes.copy()
        return p2

    if isinstance(node, RandomResizedCrop):
        p2 = dict(params)
        box = np.asarray(params["box"], dtype=np.float32).copy()
        inv = (1.0 / scales.astype(np.float32))[:, None]
        box *= inv
        h_lim = scaled_shapes[:, 0].astype(np.float32)
        w_lim = scaled_shapes[:, 1].astype(np.float32)
        box[:, 0] = np.clip(box[:, 0], 0.0, h_lim)
        box[:, 2] = np.clip(box[:, 2], box[:, 0], h_lim)
        box[:, 1] = np.clip(box[:, 1], 0.0, w_lim)
        box[:, 3] = np.clip(box[:, 3], box[:, 1], w_lim)
        p2["box"] = box
        p2["_in"] = scaled_shapes.copy()
        return p2

    if isinstance(node, (RandomCrop, CenterCrop)):
        p2 = dict(params)
        p2["start"] = np.asarray(params["start"], dtype=np.int64) // scales[:, None]
        p2["_in"] = scaled_shapes.copy()
        return p2

    if isinstance(params, dict) and "_in" in params:
        p2 = dict(params)
        p2["_in"] = scaled_shapes.copy()
        return p2
    return params


def rescale_params_for_dct(
    chain: Any,
    params: Any,
    dct_scales: np.ndarray,
    full_shapes: np.ndarray,
    base_boxes: np.ndarray,
) -> Any:
    """Adjust drawn ``params`` for per-sample DCT downscale denominators ``dct_scales`` (no-op if all 1)."""
    scales = np.asarray(dct_scales, dtype=np.int64).reshape(-1)
    if len(scales) == 0 or np.all(scales == 1):
        return params
    full = np.asarray(full_shapes, dtype=np.int64)
    base = np.asarray(base_boxes, dtype=np.int64)
    nd = base.shape[1] // 2
    s_col = scales[:, None]
    full_s = np.where(s_col == 1, full, -(-full // s_col))
    base_lo_s = np.where(s_col == 1, base[:, :nd], np.maximum(base[:, :nd], 0) // s_col)
    base_hi_s = np.where(
        s_col == 1,
        base[:, nd:],
        np.minimum(full_s, -(-np.maximum(base[:, nd:], 0) // s_col)),
    )
    scaled_base_shapes = np.maximum(base_hi_s - base_lo_s, 0)
    return _rescale_node_params(chain, params, scales, scaled_base_shapes)


@dataclass(frozen=True)
class Plan:
    """One batch. Per sample: rows (sampling-index rows), record, label (or None), base (the sampling box in record
    coordinates), params (drawn inside base), boxes (the enclosing region read, record coordinates), units (CSR unit
    ids). Per piece (each sample's header, then each unit): piece_sample, piece_unit (-1 for a header), fid, offset,
    size. reads: the coalesced reads covering every piece. regions: exact multi-box CSR ``Regions`` in record
    coordinates that produced ``units``. A codec with leading axes (``lead_dims``: video's frames) has ``lead`` of
    them first in ``base`` and ``boxes``, and ``clip`` (n, frames): the frame numbers each sample's clip is.
    """

    rows: np.ndarray
    record: np.ndarray
    label: np.ndarray | None
    base: np.ndarray
    params: Any
    boxes: np.ndarray
    units: Units
    piece_sample: np.ndarray
    piece_unit: np.ndarray
    fid: np.ndarray
    offset: np.ndarray
    size: np.ndarray
    reads: Coalesced
    regions: Regions | None = None
    lead: int = 0
    clip: np.ndarray | None = None
    temporal_window: int | None = None
    temporal_index: np.ndarray | None = None
    dct_scales: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.rows)

    def slim(self) -> Plan:
        """This plan without its per-piece arrays (pieces, units, reads, regions).

        What remains (rows, record, label, base, params, boxes) is all a consumer of an already prepared decode needs,
        and it is a few KB instead of tens of MB when a worker hands the plan to the main process.
        """
        empty = np.zeros(0, np.int64)
        return Plan(
            self.rows,
            self.record,
            self.label,
            self.base,
            self.params,
            self.boxes,
            Units(np.zeros(len(self) + 1, np.int64), empty),
            empty,
            empty,
            empty,
            empty,
            empty,
            type(self.reads)(empty, empty, empty, empty, empty),
            None,
            self.lead,
            self.clip,
            self.temporal_window,
            self.temporal_index,
            self.dct_scales,
        )

    @property
    def spatial_base(self) -> np.ndarray:
        """``base`` without the leading axes: the box the chain draws inside."""
        nd = self.base.shape[1] // 2
        return np.concatenate(
            [self.base[:, self.lead : nd], self.base[:, nd + self.lead :]], 1
        )

    @property
    def spatial_boxes(self) -> np.ndarray:
        """``boxes`` without the leading axes."""
        nd = self.boxes.shape[1] // 2
        return np.concatenate(
            [self.boxes[:, self.lead : nd], self.boxes[:, nd + self.lead :]], 1
        )

    @property
    def origin(self) -> np.ndarray:
        """Where each sample's region starts inside its base box: the chain's ``origin``."""
        nd = self.base.shape[1] // 2
        return self.boxes[:, self.lead : nd] - self.base[:, self.lead : nd]


# Bytes two ranges of one file may lie apart and still be read as one. A restart-coded unit (a JPEG MCU segment) ends
# 2 bytes before the next one starts (the RSTn marker between them), so a gap of 0 turns every neighbouring pair of a
# crop into its own read (~170k preads for one 128-image multi-view batch, ~3k at 16). 16 bridges the marker (and an
# odd skipped tiny unit), so the extra bytes read are about the markers themselves. Larger gaps are for storage whose
# requests cost much more than bytes; ``gap=0`` merges only ranges that touch or overlap.
COALESCE_GAP = 16


class Planner:
    """Turns sampler rows into a :class:`Plan`: draws, regions, codec units and coalesced reads."""

    def __init__(
        self,
        codec,
        records: Records,
        chain: Any = None,
        *,
        index: SamplingIndex | None = None,
        sampler: Sampler | None = None,
        gap: int = COALESCE_GAP,
        full_decode: bool = False,
        windows: ClipWindows | None = None,
    ):
        self.codec, self.records, self.chain = codec, records, chain
        self.full_decode = bool(full_decode)
        self.windows = windows
        if int(getattr(codec, "lead_dims", 0)) and windows is None:
            raise ValueError(
                f"{type(codec).__name__} samples clips: pass windows=ClipWindows(frames, stride)"
            )
        self.index = index if index is not None else SamplingIndex.whole(len(records))
        self.sampler = sampler if sampler is not None else Uniform()
        self.gap = int(gap)

    def plan(
        self,
        rng: np.random.Generator | None,
        n: int,
        rows=None,
        *,
        full_decode: bool = False,
        draw_rngs: Any = None,
    ) -> Plan:
        """A plan for ``n`` samples drawn by the sampler (or for the given sampling-index rows).

        When ``full_decode=True`` (used by ``reference=True``, or always for a planner built with
        ``full_decode=True``), skips selective region pushdown and plans full-base unit reads while still drawing
        identical transform parameters from ``rng``.

        ``draw_rngs`` (a :class:`~stable_datasets.loading._rng.SampleRngs`) replaces ``rng`` for the chain's parameter
        draws: each sample then draws from its own generator keyed on ``(seed, epoch, sample_pos)``, independent of
        batch composition. ``rng`` is still what the sampler uses to pick ``rows`` when none are given.
        """
        full_decode = full_decode or self.full_decode
        rec, codec = self.records, self.codec
        rows = (
            self.sampler.draw(rng, self.index, n)
            if rows is None
            else np.asarray(rows, np.int64)
        )
        record = np.asarray(self.index.record, np.int64)[rows]
        full = codec.shapes(rec.meta, record)
        nd = full.shape[1]
        lead = int(getattr(codec, "lead_dims", 0))
        base = self._base(
            rng if draw_rngs is None else draw_rngs.counter, rows, full, lead
        )
        base = np.concatenate(
            [np.clip(base[:, :nd], 0, full), np.clip(base[:, nd:], 0, full)], 1
        )
        sd = nd - lead
        base_shapes = base[:, nd + lead :] - base[:, lead:nd]
        params = _chain_draw(
            self.chain, rng if draw_rngs is None else draw_rngs, base_shapes
        )
        clip = None if not lead else self.windows.frame_ids(base[:, 0])
        temporal_window = temporal_index = None
        if lead and not full_decode:
            keep = _frame_positions(self.chain, clip.shape[1])
            if keep is not None:
                temporal_window = int(clip.shape[1])
                temporal_index = np.asarray(keep, dtype=np.int64)
                clip = clip[:, temporal_index]
        tubelet = (
            self._tubelet(params, clip.shape[1]) if lead and not full_decode else None
        )
        if full_decode:
            local_regions = Regions.full(base_shapes)
        else:
            local_regions = _chain_regions(self.chain, params, base_shapes)
            # At reduced DCT scale 1/d (d > 1), bilinear roi_align runs in 1/d pixel space, so add a 1-scaled-pixel
            # (= d full-res pixels) margin around each region box to prevent false border edges.
            codec_scale = getattr(codec, "dct_scale", "1/1")
            if codec_scale != "1/1" and local_regions.num_boxes > 0:
                from ..pipeline.dct import DCT_SCALE_DENOM, select_dct_scales

                if codec_scale == "auto":
                    per_sample_d = select_dct_scales(self.chain, params, base_shapes)
                else:
                    per_sample_d = np.full(
                        len(rows),
                        int(DCT_SCALE_DENOM.get(codec_scale, 1)),
                        dtype=np.int64,
                    )
                if np.any(per_sample_d > 1):
                    pad = per_sample_d[local_regions.sample_ids()][:, None]
                    b = local_regions.boxes.copy()
                    b[:, :sd] -= pad
                    b[:, sd:] += pad
                    local_regions = Regions(
                        b, local_regions.offsets, kind=local_regions.kind
                    ).clip(base_shapes)
        record_regions = local_regions.translate(base[:, lead:nd]).clip(full[:, lead:])
        if lead:
            record_regions = _lift_clip(record_regions, clip, tubelet)
        scales = _dct_denominators(
            self.chain,
            params,
            base_shapes,
            getattr(codec, "dct_scale", None),
            len(rows),
        )
        # windows is omitted: this method already placed the clip, and decode_plan would draw another window.
        byte = decode_plan(
            codec,
            rec,
            rows,
            index=self.index,
            regions=record_regions,
            clip=clip,
            gap=self.gap,
            dct_scales=scales,
        )
        return Plan(
            byte.rows,
            byte.record,
            byte.label,
            base,
            params,
            byte.boxes,
            byte.units,
            byte.piece_sample,
            byte.piece_unit,
            byte.fid,
            byte.offset,
            byte.size,
            byte.reads,
            record_regions,
            byte.lead,
            byte.clip if byte.clip is not None else clip,
            temporal_window,
            temporal_index,
            scales if scales is not None else byte.dct_scales,
        )

    def _base(self, rng, rows, full, lead):
        """Each row's sampling box in record coordinates; for clips, the window the sampler placed."""
        if not lead:
            return self.index.boxes(rows, full)
        nd = full.shape[1]
        base = np.concatenate([np.zeros_like(full), full], 1)
        if self.index.box is not None:
            box = np.asarray(self.index.box, np.int64)[rows]
            if box.shape[1] == 2 * nd:
                base = box.copy()
            elif box.shape[1] == 2 * lead:
                base[:, :lead], base[:, nd : nd + lead] = box[:, :lead], box[:, lead:]
            else:
                raise ValueError(
                    f"a clip index box has {box.shape[1]} columns, expected {2 * lead} or {2 * nd}"
                )
        start = self.windows.start(rng, base[:, 0], base[:, nd])
        base[:, 0], base[:, nd] = start, start + self.windows.span
        return base

    def _tubelet(self, params, frames):
        """The chain's tubelet ``PatchMask`` with its kept tubelets drawn for clips of ``frames`` frames, else None."""
        found = _find_tubelet(self.chain, params)
        if found is None:
            return None
        op, p = found
        idx = op.tubelet_indices(p, frames)
        return idx, int(op.tubelet_size), p["_grid_hw"]


def _dct_denominators(
    chain: Any, params: Any, shapes: np.ndarray, codec_scale: Any, n: int
) -> np.ndarray | None:
    """Per-sample DCT denominators for a restart-JPEG codec, or ``None`` at full resolution."""
    if codec_scale is None or codec_scale == "1/1":
        return None
    from ..pipeline.dct import DCT_SCALE_DENOM, select_dct_scales

    if codec_scale == "auto":
        return np.asarray(select_dct_scales(chain, params, shapes), dtype=np.int32)
    return np.full(n, int(DCT_SCALE_DENOM.get(str(codec_scale), 1)), dtype=np.int32)


def _torch_sample(x: Any, codec: Any, lead: int):
    """One reference-decoded sample as a channels-first tensor, or a dict of them for a volume."""
    import torch

    if isinstance(x, Mapping):
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in x.items()}
    t = torch.from_numpy(np.ascontiguousarray(x))
    if lead:
        return t.permute(0, 3, 1, 2)
    return t.permute(2, 0, 1) if codec.channels_last else t[None]


def decode_sample(plan: Plan, planner: Planner, buf, piece_start, i: int):
    """Sample ``i`` via the codec reference decoder (channels-first image or volume dict)."""
    import torch

    mine = np.flatnonzero(plan.piece_sample == i)
    head_piece = mine[plan.piece_unit[mine] == -1][0]
    units = mine[plan.piece_unit[mine] >= 0]
    header = buf[
        piece_start[head_piece] : piece_start[head_piece] + plan.size[head_piece]
    ]
    pieces = [buf[piece_start[p] : piece_start[p] + plan.size[p]] for p in units]
    r = int(plan.record[i])
    codec, row = planner.codec, planner.records.row(r)
    if plan.lead:
        x = codec.decode_units(
            header,
            pieces,
            plan.piece_unit[units],
            row,
            plan.boxes[i],
            frames=plan.clip[i],
        )
        return torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2)
    x = codec.decode_units(header, pieces, plan.piece_unit[units], row, plan.boxes[i])
    if isinstance(x, Mapping):
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in x.items()}
    t = torch.from_numpy(np.ascontiguousarray(x))
    return t.permute(2, 0, 1) if codec.channels_last else t[None]


def prepare_decode(
    plan: Plan,
    planner: Planner,
    buf: np.ndarray,
    piece_start: np.ndarray,
    decode_fast: Any,
    *,
    reference: bool = False,
) -> Any:
    """The CPU half of the dataset package's decoder, or ``None`` when that decoder has none.

    ``decode_fast`` is unused: decode entries live in the dataset package's registry, not this package's view registry.
    """
    del decode_fast
    if reference:
        return None
    codec = planner.codec
    ensure_decode_paths()
    sig = codec_signature(codec)
    entry = lookup_decode(codec.name, sig, "cuda")
    if entry is None or entry.prepare is None:
        entry = lookup_decode(codec.name, sig, "cpu")
    if entry is None or entry.prepare is None:
        return None
    return entry.prepare(plan, DecodeBinding(codec, planner.records), buf, piece_start)


def decode_plan_canvas(
    plan: Plan,
    planner: Planner,
    buf: np.ndarray,
    piece_start: np.ndarray,
    *,
    decode_fast: Any = None,
    device: str = "cpu",
    prepared: Any = None,
    reference: bool = False,
) -> tuple[Any | None, list | None, Any, np.ndarray, np.ndarray]:
    """Decode ``plan`` with :func:`stable_datasets.loading.decode_batch`.

    A matched image or video decoder returns a canvas, which the view stage reads without slicing each sample. The
    reference path returns one channels-first tensor per sample. ``prepared`` is the CPU half of that decoder
    (a ``CanvasPlan`` for JPEG) and is forwarded to ``decode_batch``.

    Returns ``(canvas_or_none, decoded_list_or_none, effective_params, effective_origins, dct_scales)``.
    """
    del decode_fast, piece_start
    codec = planner.codec
    result = decode_batch(
        plan,
        buf,
        device,
        records=planner.records,
        codec=codec,
        reference=reference,
        prepared=prepared,
    )
    if is_decoded_canvas(result):
        dct_scales = np.asarray(result.dct_scales, dtype=np.int32)
        eff_origin = result.scaled_origin_in_base(plan.spatial_base)
        eff_params = rescale_params_for_dct(
            planner.chain,
            plan.params,
            dct_scales,
            result.full_shapes,
            plan.spatial_base,
        )
        return result, None, eff_params, eff_origin, dct_scales

    decoded = [_torch_sample(x, codec, plan.lead) for x in result]
    codec_denom = getattr(codec, "dct_denom", None)
    if codec_denom is not None and int(codec_denom) > 1:
        d = int(codec_denom)
        dct_scales = np.full(len(plan), d, dtype=np.int32)
        full = codec.shapes(planner.records.meta, plan.record)
        nd = plan.base.shape[1] // 2
        box_lo_s = np.maximum(plan.boxes[:, :nd], 0) // d
        base_lo_s = np.maximum(plan.base[:, :nd], 0) // d
        eff_origin = box_lo_s - base_lo_s
        eff_params = rescale_params_for_dct(
            planner.chain, plan.params, dct_scales, full, plan.base
        )
        return None, decoded, eff_params, eff_origin, dct_scales
    return None, decoded, plan.params, plan.origin, np.ones(len(plan), dtype=np.int32)


def fetch_and_decode(
    plan: Plan,
    planner: Planner,
    source,
    *,
    decode_fast: Any = None,
    device: str = "cpu",
) -> list:
    """Execute a plan: read, decode via decode-stage ``FAST`` (when provided) or reference, and apply the chain."""
    from ..pipeline.ops.temporal import bind_plan_temporal_keep

    with bind_plan_temporal_keep(plan):
        buf, piece_start = fetch(plan, source)
        canvas, decoded, eff_params, eff_origin, _ = decode_plan_canvas(
            plan, planner, buf, piece_start, decode_fast=decode_fast, device=device
        )
        if canvas is not None:
            decoded = [canvas.slice_sample(i) for i in range(len(plan))]
        return [
            _chain_apply(planner.chain, decoded[i], eff_params, i, eff_origin[i])
            for i in range(len(plan))
        ]
