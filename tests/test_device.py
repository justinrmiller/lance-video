from __future__ import annotations

import sys
import types

import pytest

from lance_video import device as device_mod
from lance_video.device import autodetect_device, resolve_device


def test_autodetect_returns_known_device() -> None:
    assert autodetect_device() in {"cuda", "mps", "cpu"}


def test_autodetect_prefers_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert autodetect_device() == "cuda"


def test_autodetect_uses_mps_when_no_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert autodetect_device() == "mps"


def test_autodetect_falls_back_to_cpu_when_no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert autodetect_device() == "cpu"


def test_autodetect_falls_back_to_cpu_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    assert autodetect_device() == "cpu"


def test_resolve_passthrough() -> None:
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("cuda") == "cuda"
    assert resolve_device("mps") == "mps"


def test_resolve_auto_uses_autodetect(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device_mod, "autodetect_device", lambda: "cuda")
    assert resolve_device("auto") == "cuda"


def test_resolve_unknown_rejected() -> None:
    with pytest.raises(ValueError):
        resolve_device("tpu")
