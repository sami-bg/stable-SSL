"""Restart-JPEG test frames shared by loader and kernel unit tests."""

from __future__ import annotations

import io

import numpy as np
import pytest

from stable_datasets.codecs import jpeg_restart as codec

Image = pytest.importorskip("PIL.Image")
pytest.importorskip("numba")


def frames(n=3, h=136, w=200, seed=0):
    """Photo-like frames with gradients, edges, and noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    out = []
    for i in range(n):
        x = np.stack(
            [
                (xx * (i + 1) + yy) % 256,
                (yy * 2 + 40 * i) % 256,
                ((xx // 16 + yy // 16) % 2) * 200,
            ],
            -1,
        )
        out.append(np.clip(x + rng.normal(0, 12 * i, x.shape), 0, 255).astype(np.uint8))
    return out


def restart_coded(imgs, gray=False, **save):
    """Pillow JPEGs re-coded with a restart marker after every MCU."""
    blobs = []
    for x in imgs:
        b = io.BytesIO()
        Image.fromarray(x[..., 0] if gray else x).save(b, "JPEG", **save)
        blobs.append(np.frombuffer(b.getvalue(), np.uint8))
    off = np.concatenate(([0], np.cumsum([len(b) for b in blobs]))).astype(np.int64)
    buf, off, status = codec.to_restart(np.concatenate(blobs), off)
    assert (status >= 0).all()
    info = codec.probe(buf, off)
    seg, seg_off, ok = codec.segment_lengths(buf, off, info)
    assert ok.all()
    return [
        (np.asarray(buf[off[f] : off[f + 1]]), seg[seg_off[f] : seg_off[f + 1]])
        for f in range(len(imgs))
    ]
