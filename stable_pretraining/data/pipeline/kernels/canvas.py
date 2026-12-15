"""A padded batch of images or clips the view kernels read.

The dataset package returns its own canvas from ``decode_batch``. This one is the canvas the training loader packs
from tensors it already holds, with the same fields and the same two methods the view kernels call.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PackedCanvas:
    """One padded batch: ``canvas`` is ``(B, H_max, W_max, C)`` or a clip ``(B, T, ...)``.

    ``origins`` and ``boxes`` are ``(B, 2)`` and ``(B, 4)`` in scaled record coordinates. ``channels`` is ``(B,)``,
    ``dct_scales`` is ``(B,)`` and ``full_shapes`` is ``(B, 2)``.
    """

    canvas: Any
    origins: np.ndarray
    boxes: np.ndarray
    channels: np.ndarray
    dct_scales: np.ndarray
    full_shapes: np.ndarray

    def scaled_origin_in_base(self, base_boxes: np.ndarray) -> np.ndarray:
        """Per-sample region origin relative to ``base_boxes``, in scaled record coordinates, shape ``(B, 2)``."""
        base = np.asarray(base_boxes, dtype=np.int64)
        scales = self.dct_scales.astype(np.int64)[:, None]
        base_lo = np.where(scales == 1, base[:, :2], np.maximum(base[:, :2], 0) // scales)
        return self.boxes[:, :2] - base_lo

    def slice_sample(self, i: int):
        """Sample ``i`` as ``(C, H, W)`` or ``(T, C, H, W)`` on the canvas device."""
        import torch

        ly0 = int(self.boxes[i, 0] - self.origins[i, 0])
        lx0 = int(self.boxes[i, 1] - self.origins[i, 1])
        ly1 = int(self.boxes[i, 2] - self.origins[i, 0])
        lx1 = int(self.boxes[i, 3] - self.origins[i, 1])
        ch = int(self.channels[i])
        sl = self.canvas[i][..., ly0:ly1, lx0:lx1, :ch]
        if isinstance(sl, np.ndarray):
            sl = torch.from_numpy(np.ascontiguousarray(sl))
        return sl.movedim(-1, -3)
