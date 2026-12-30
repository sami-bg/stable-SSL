"""Shared CUDA test parametrization flags for loader and pipeline suites."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

REAL_CUDA = (
    [pytest.param("cuda", id="real-cuda", marks=pytest.mark.gpu)]
    if torch.cuda.is_available()
    else []
)
