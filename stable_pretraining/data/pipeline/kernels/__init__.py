"""Fused view kernels (2D/video, 3D volume, audio, 1D, text), the JAX backend, and the ``FAST`` registry that selects them.

``FAST`` maps a static key ``(stage, codec, signature, device)`` to a fast path, chosen once when a loader or pipeline
is built. There are two stages: ``"decode"`` turns the planned bytes into a padded canvas (for example the GPU JPEG
decode), and ``"view"`` applies the fused view ops (crop, flip, color jitter, normalize, ...) to that canvas or to a
batch of tensors. When nothing matches, the reference ``Op.apply`` path runs instead.

Import the rest from its submodule (``.registry``, ``.views``, ``.jax``, ``.trailing``, ...).
A decode canvas is a ``DecodedCanvas`` from the datasets package. The training loader packs tensors into one.
"""

from __future__ import annotations

from .registry import FAST, list_fast, lookup_fast, select_fast
from .trailing import TrailingCompiled, compile_trailing_op, run_trailing_ops
from .views import execute_view_fast_dict, select_view_fast


__all__ = [
    "FAST",
    "TrailingCompiled",
    "compile_trailing_op",
    "execute_view_fast_dict",
    "list_fast",
    "lookup_fast",
    "run_trailing_ops",
    "select_fast",
    "select_view_fast",
]
