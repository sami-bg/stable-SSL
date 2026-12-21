"""Pytest configuration and shared fixtures."""

import shutil
from pathlib import Path

import pytest
import torch


def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line("markers", "unit: Unit tests (fast, no GPU required)")
    config.addinivalue_line(
        "markers", "integration: Integration tests (slow, may require GPU)"
    )
    config.addinivalue_line("markers", "gpu: Tests that require GPU")
    config.addinivalue_line("markers", "slow: Tests that take a long time to run")
    config.addinivalue_line(
        "markers", "download: Tests that download data from the internet"
    )
    config.addinivalue_line(
        "markers",
        "regression: Regression tests (all methods, fake data, CPU-only, checks registry)",
    )
    config.addinivalue_line(
        "markers",
        "ddp: Multi-GPU DDP tests (requires srun with >=2 GPUs)",
    )


def _cuda_usable() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        torch.empty(1, device="cuda")
        torch.cuda.synchronize()
        return True
    except Exception:
        return False


def pytest_collection_modifyitems(config, items):
    skip_gpu = pytest.mark.skip(reason="GPU not usable (unavailable or busy)")
    skip_ddp = pytest.mark.skip(reason="DDP requires >=2 GPUs (use srun --gpus=N)")
    cuda_ok = _cuda_usable()
    for item in items:
        if "ddp" in item.keywords and torch.cuda.device_count() < 2:
            item.add_marker(skip_ddp)
        elif "gpu" in item.keywords and not cuda_ok:
            item.add_marker(skip_gpu)


@pytest.fixture
def device():
    import os

    if torch.cuda.is_available() and not os.environ.get("FORCE_CPU"):
        return torch.device("cuda")
    return torch.device("cpu")


@pytest.fixture
def mock_batch(device):
    batch_size = 4
    return {
        "image": torch.randn(batch_size, 3, 224, 224, device=device),
        "label": torch.randint(0, 10, (batch_size,), device=device),
        "index": torch.arange(batch_size, device=device),
    }


@pytest.fixture(scope="session")
def temp_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("test_outputs")


@pytest.fixture(autouse=True)
def _reset_performance_fallback_tracking():
    from stable_pretraining.data.pipeline._fallbacks import reset_fallbacks

    reset_fallbacks()
    try:
        from stable_datasets.core.fallbacks import reset_fallbacks as _sds_reset

        _sds_reset()
    except ImportError:
        pass
    yield
    reset_fallbacks()
    try:
        from stable_datasets.core.fallbacks import reset_fallbacks as _sds_reset

        _sds_reset()
    except ImportError:
        pass


@pytest.fixture(autouse=True)
def _isolate_spt_config(tmp_path):
    from stable_pretraining._config import get_config
    from stable_pretraining.registry import _scanner

    cfg = get_config()
    original = cfg._cache_dir
    cfg._cache_dir = str(tmp_path)
    _scanner.invalidate_ttl()

    yield

    _scanner.invalidate_ttl()
    cfg._cache_dir = original
    outputs = Path("outputs")
    if outputs.is_dir():
        shutil.rmtree(outputs, ignore_errors=True)
