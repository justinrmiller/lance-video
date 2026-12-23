from __future__ import annotations

import os
import socket
import stat
import sys
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

from lance_video import vlm_server
from lance_video.vlm import LocalVLM, VLMError

_FIND_MODEL = vlm_server.find_model  # conftest replaces it in the module

_SERVER = """\
#!{python}
import http.server, sys, time
started = time.monotonic()
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(503 if time.monotonic() - started < 0.4 else 200)
        self.end_headers()
        self.wfile.write(b'{{"status": "ok"}}')
    def log_message(self, *args):
        pass
port = int(sys.argv[sys.argv.index("--port") + 1])
http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""


@pytest.fixture
def url() -> Iterator[str]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    yield f"http://127.0.0.1:{port}"
    vlm_server.stop()


def _install(monkeypatch: pytest.MonkeyPatch, folder: Path, script: str) -> None:
    program = folder / "llama-server"
    program.write_text(script)
    program.chmod(program.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(vlm_server, "find_model", lambda: folder / "model.gguf")


def test_starts_waits_for_loading_and_stops(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, url: str
) -> None:
    _install(monkeypatch, tmp_path, _SERVER.format(python=sys.executable))
    LocalVLM(url).check()
    process = vlm_server._process
    assert process is not None and process.poll() is None
    LocalVLM(url).check()
    assert vlm_server._process is process  # already running, so left alone
    vlm_server.stop()
    assert process.poll() is not None
    with pytest.raises(OSError):
        urllib.request.urlopen(url + "/health", timeout=2)


def test_reports_why_the_server_stopped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, url: str
) -> None:
    _install(monkeypatch, tmp_path, "#!/bin/sh\necho out of memory\nexit 1\n")
    with pytest.raises(VLMError, match="stopped while starting: out of memory"):
        LocalVLM(url).check()


def test_cancelling_while_loading_stops_the_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, url: str
) -> None:
    _install(monkeypatch, tmp_path, _SERVER.format(python=sys.executable))

    def cancel() -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        LocalVLM(url).check(cancel)
    assert vlm_server._process is None


@pytest.mark.parametrize("model", ["default", "some/mlx-model"])
def test_reports_nothing_running_when_it_cannot_start_one(url: str, model: str) -> None:
    with pytest.raises(VLMError, match="is llama-server or"):
        LocalVLM(url, model).check()


def test_never_starts_for_another_machine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install(monkeypatch, tmp_path, "")
    assert vlm_server._command("http://192.168.1.5:8080") is None
    assert vlm_server._command("http://127.0.0.1:8080") is not None


def test_finds_the_first_file_and_projector(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    snapshot = tmp_path / "models--org--Qwen4-35B-A3B-GGUF" / "snapshots" / "abc"
    (snapshot / "Q4").mkdir(parents=True)
    for name in ("mmproj-F16", "Q4/Qwen4-00001-of-00002", "Q4/Qwen4-00002-of-00002"):
        (snapshot / f"{name}.gguf").touch()
    monkeypatch.delenv(vlm_server.MODEL_ENV, raising=False)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    model = _FIND_MODEL()
    assert model == snapshot / "Q4" / "Qwen4-00001-of-00002.gguf"
    assert vlm_server.find_projector(model) == snapshot / "mmproj-F16.gguf"


def test_model_can_be_chosen(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(vlm_server.MODEL_ENV, str(tmp_path / "missing.gguf"))
    with pytest.raises(vlm_server.ServerStartError, match="not a file"):
        _FIND_MODEL()
    (tmp_path / "missing.gguf").touch()
    assert _FIND_MODEL() == tmp_path / "missing.gguf"
