"""CUDA test doubles and device fixtures that do not import loader test modules.

Loader test modules skip collection when optional packages such as numba are
absent. Pipeline tests still need the fake CUDA runtime and device parameters,
so those fixtures live here.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools

import pytest
import torch

from stable_pretraining.data.loader import engine
from stable_pretraining.data.loader.stages import prefetch_cuda
from stable_pretraining.data.pipeline.kernels import registry
from stable_pretraining.tests.support.cuda_flags import REAL_CUDA


class FakeStream:
    """Stand-in CUDA stream that records waits and synchronizes."""

    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_stream(self, other):
        self.log.append(f"wait {self.name}<-{other.name}")

    def synchronize(self):
        self.log.append(f"sync {self.name}")


class FakeEvent:
    """Stand-in CUDA event that records the stream it was recorded on."""

    def __init__(self, log):
        self.log = log

    def record(self, stream):
        self.log.append(f"record {stream.name}")

    def query(self):
        return True


class FakeCuda:
    """Recording stand-in for the ``torch.cuda`` surface ``prefetch_cuda`` uses."""

    def __init__(self):
        self.log: list[str] = []
        self.default = FakeStream("default", self.log)
        self.loader = FakeStream("loader", self.log)
        self.active = "default"
        self.streams_created = 0

    def Stream(self, device):  # noqa: N802
        self.streams_created += 1
        return self.loader

    def Event(self):  # noqa: N802
        return FakeEvent(self.log)

    @contextlib.contextmanager
    def stream(self, stream):
        prev, self.active = self.active, stream.name
        try:
            yield
        finally:
            self.active = prev

    def current_stream(self, device):
        return self.default


def _decode_on_cpu(fn, *args, **kwargs):
    kwargs["device"] = "cpu"
    return fn(*args, **kwargs)


@pytest.fixture
def fake_cuda(monkeypatch):
    """Make a CPU-only machine behave like it has one CUDA device (CUDA FAST entries run on CPU tensors)."""
    registry.ensure_builtin_fast_paths()
    for key, entry in list(registry.FAST.items()):
        stage, _, _, device = key
        if device != "cuda" or stage not in ("decode", "view"):
            continue
        fn = entry.fn
        if stage == "decode":
            fn = functools.partial(_decode_on_cpu, entry.fn)
        monkeypatch.setitem(
            registry.FAST, key, dataclasses.replace(entry, fn=fn, available=None)
        )
    runtime = FakeCuda()
    monkeypatch.setattr(engine, "cuda_available", lambda: True)
    monkeypatch.setattr(engine, "to_device", lambda obj, device: obj)
    monkeypatch.setattr(
        engine, "prefetch_cuda", functools.partial(prefetch_cuda, runtime=runtime)
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    return runtime


@pytest.fixture(params=["cpu", *REAL_CUDA])
def tensor_device(request):
    """Where op tests build their tensors: the CPU everywhere, plus the real GPU where there is one."""
    return request.param


@pytest.fixture(params=[pytest.param("fake", id="fake-cuda"), *REAL_CUDA])
def cuda_runtime(request):
    """The CUDA ``PlanLoader`` runs against, ``"fake"`` (CPU-simulated) everywhere plus ``"cuda"`` where there is a GPU."""
    if request.param == "fake":
        request.getfixturevalue("fake_cuda")
    return request.param
