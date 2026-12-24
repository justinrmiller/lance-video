"""Starts llama.cpp's `llama-server` when the local model is needed and isn't running.

Only model files already on this machine are used; nothing is downloaded. The server
belongs to this process and stops with it, and unloads its model while idle.
"""

from __future__ import annotations

import atexit
import contextlib
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import IO
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

# The .gguf file to serve, instead of a Qwen 4 found in the Hugging Face cache.
MODEL_ENV = "LV_VLM_GGUF"

_START_TIMEOUT_SECONDS = 300.0
_IDLE_SECONDS = 300
_CONTEXT_TOKENS = 32768

_lock = threading.Lock()
_process: subprocess.Popen[bytes] | None = None


class ServerStartError(RuntimeError):
    pass


def find_model() -> Path | None:
    """Return the first file of the model to serve, or None if there is none here."""
    if chosen := os.environ.get(MODEL_ENV):
        path = Path(chosen).expanduser()
        if not path.is_file():
            raise ServerStartError(f"{MODEL_ENV} is set to {chosen}, which is not a file")
        return path
    from huggingface_hub.constants import HF_HUB_CACHE

    found = [
        path
        for path in Path(HF_HUB_CACHE).glob("models--*Qwen4*GGUF/snapshots/*/**/*.gguf")
        if "mmproj" not in path.name and ("-of-" not in path.name or "-00001-of-" in path.name)
    ]
    return max(found, key=lambda p: p.stat().st_mtime, default=None)


def model_name() -> str | None:
    """The name of the model that would be served, or None if there is none here."""
    model = find_model()
    return short_name(model.name) if model else None


def short_name(model: str) -> str:
    """A model's name without its folders, `.gguf` and part number."""
    return re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", model.rsplit("/", 1)[-1])


def find_projector(model: Path) -> Path | None:
    """Return the file that lets `model` see pictures, kept beside it or one folder up."""
    for folder in (model.parent, model.parent.parent):
        if found := sorted(folder.glob("*mmproj*.gguf")):
            return found[0]
    return None


def ensure_running(base_url: str, *, check_cancelled: Callable[[], None] = lambda: None) -> None:
    """Make sure a server answers at `base_url`, starting one if it can be started here.

    Does nothing for other machines, or when llama.cpp or a model is missing, so the
    caller's own request then reports that nothing is running.
    """
    global _process
    with _lock:
        deadline = time.monotonic() + _START_TIMEOUT_SECONDS
        state = _state(base_url)
        log: IO[bytes] | None = None
        if state == "down":
            command = _command(base_url)
            if command is None:
                return
            stop()
            logger.info("starting %s", " ".join(command))
            log = tempfile.TemporaryFile()  # noqa: SIM115 - the server keeps writing to it
            _process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT
            )
        try:
            while state != "ready":
                check_cancelled()
                if log is not None and _process is not None and _process.poll() is not None:
                    raise ServerStartError(f"llama-server stopped while starting: {_tail(log)}")
                if time.monotonic() > deadline:
                    raise ServerStartError(f"the model at {base_url} took too long to load")
                time.sleep(0.25)
                state = _state(base_url)
        except BaseException:
            if log is not None:
                stop()
            raise
        finally:
            if log is not None:
                log.close()


def stop() -> None:
    """Stop the server this process started, if any."""
    global _process
    process, _process = _process, None
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


atexit.register(stop)


def _state(base_url: str) -> str:
    """ "ready", "loading", or "down" when nothing is listening."""
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/health", timeout=10):
            return "ready"
    except urllib.error.HTTPError as exc:
        # llama-server says 503 until its model is loaded. Leave the rest to the caller.
        return "loading" if exc.code == 503 else "ready"
    except urllib.error.URLError as exc:
        return "down" if isinstance(exc.reason, ConnectionRefusedError) else "ready"
    except OSError:
        return "ready"


def _command(base_url: str) -> list[str] | None:
    url = urlsplit(base_url)
    program = shutil.which("llama-server")
    if url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost") or not program:
        return None
    model = find_model()
    if model is None:
        return None
    command = [program, "--offline", "-m", str(model)]
    if projector := find_projector(model):
        command += ["--mmproj", str(projector)]
    command += ["--host", "127.0.0.1", "--port", str(url.port or 80)]
    command += ["-c", str(_CONTEXT_TOKENS), "-np", "1"]
    return [*command, "--sleep-idle-seconds", str(_IDLE_SECONDS)]


def _tail(log: IO[bytes]) -> str:
    with contextlib.suppress(OSError):
        log.seek(0)
        return log.read().decode(errors="replace").strip()[-300:]
    return ""
