"""Collection hooks for ported kernel unit tests."""

from __future__ import annotations

import pytest


def pytest_collection_modifyitems(items):
    prefix = "/tests/unit/kernels/"
    for item in items:
        if prefix in str(item.path).replace("\\", "/"):
            item.add_marker(pytest.mark.unit)
