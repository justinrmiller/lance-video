"""Client for a local vision-language model such as Qwen 4.

llama.cpp's `llama-server` and `mlx_vlm.server` expose the same OpenAI-style chat
endpoint, including images and enforced JSON schemas, so one client covers both
and neither runtime is a dependency of this package.
"""

from __future__ import annotations

import base64
import http.client
import json
import logging
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from lance_video import vlm_server

logger = logging.getLogger(__name__)

DEFAULT_VLM_URL = "http://127.0.0.1:8080"
# llama-server ignores the name; mlx_vlm.server needs the one it was started with.
DEFAULT_VLM_MODEL = "default"


class VLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class LocalVLM:
    """A model served at `base_url`."""

    base_url: str = DEFAULT_VLM_URL
    model: str = DEFAULT_VLM_MODEL
    timeout_s: float = 300.0

    def __post_init__(self) -> None:
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError(f"base_url must start with http:// or https://, got {self.base_url!r}")

    def check(self, check_cancelled: Callable[[], None] = lambda: None) -> None:
        """Raise `VLMError` unless the server is up, before any slow work depends on it.

        With the default model name, a missing local server is started first.
        """
        if self.model == DEFAULT_VLM_MODEL:
            try:
                vlm_server.ensure_running(self.base_url, check_cancelled=check_cancelled)
            except (vlm_server.ServerStartError, OSError) as exc:
                raise VLMError(str(exc)) from exc
        self._request("/health", None, timeout_s=10.0)

    def served_model(self) -> str:
        """The name of the model that answers, or the configured one if the server won't say."""
        if self.model != DEFAULT_VLM_MODEL:
            return self.model
        try:
            [served] = self._request("/v1/models", None, timeout_s=10.0)["data"]
            return vlm_server.short_name(served["id"])
        except VLMError, KeyError, TypeError, ValueError, AttributeError:
            return self.model  # `mlx_vlm.server` lists every model it could load

    def ask[T: BaseModel](
        self,
        prompt: str,
        schema: type[T],
        *,
        images: Sequence[bytes] = (),
        max_tokens: int = 1024,
        attempts: int = 2,
    ) -> T:
        """Return the model's answer as a validated `schema`.

        `images` are JPEGs, shown in order before the prompt. A reply that is cut
        off or doesn't match the schema is retried, then raises `VLMError`.
        """
        content: list[dict[str, Any]] = [
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
                },
            }
            for jpeg in images
        ]
        content.append({"type": "text", "text": prompt})
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "top_p": 0.8,
            "stream": False,
            # Reasoning would use up the token budget before any JSON appears.
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "strict": True,
                    "schema": schema.model_json_schema(),
                },
            },
        }
        problem = ""
        for attempt in range(1, attempts + 1):
            reply = self._request("/v1/chat/completions", payload, timeout_s=self.timeout_s)
            try:
                choice = reply["choices"][0]
                text = choice["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise VLMError(f"unexpected reply from {self.base_url}: {reply!r:.300}") from exc
            if choice.get("finish_reason") == "length":
                problem = f"reply was cut off at {max_tokens} tokens"
            else:
                try:
                    return schema.model_validate_json(text or "")
                except ValidationError as exc:
                    problem = f"reply did not match {schema.__name__}: {exc}"
            logger.warning("attempt %d of %d: %s", attempt, attempts, problem)
        raise VLMError(problem)

    def _request(self, route: str, payload: dict[str, Any] | None, *, timeout_s: float) -> Any:
        request = urllib.request.Request(
            self.base_url.rstrip("/") + route,
            data=None if payload is None else json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:300]
            raise VLMError(f"{self.base_url} returned HTTP {exc.code}: {detail}") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise VLMError(
                f"could not get a reply from {self.base_url} ({exc}); is llama-server or "
                "mlx_vlm.server running?"
            ) from exc
        except ValueError as exc:
            raise VLMError(f"{self.base_url} did not return JSON: {exc}") from exc
