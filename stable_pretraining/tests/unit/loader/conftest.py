"""Collection hooks for ported loader unit tests."""

from __future__ import annotations

import pytest

pytest_plugins = ["stable_pretraining.tests.unit.loader.test_cuda_stages"]


def pytest_collection_modifyitems(items):
    prefix = "/tests/unit/loader/"
    for item in items:
        if prefix in str(item.path).replace("\\", "/"):
            item.add_marker(pytest.mark.unit)
