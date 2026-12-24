from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator, Sequence
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest
from pydantic import BaseModel

from lance_video.vlm import LocalVLM, VLMError


class _Scene(BaseModel):
    title: str


def _reply(content: str, finish: str = "stop") -> tuple[int, dict[str, Any]]:
    return 200, {"choices": [{"message": {"content": content}, "finish_reason": finish}]}


Serve = Callable[..., tuple[LocalVLM, list[dict[str, Any]]]]


@pytest.fixture
def serve() -> Iterator[Serve]:
    servers: list[HTTPServer] = []

    def _start(
        *replies: tuple[int, dict[str, Any]], models: Sequence[dict[str, str]] = ()
    ) -> tuple[LocalVLM, list[dict[str, Any]]]:
        queue, requests = list(replies), []

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                requests.append({"path": self.path})
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"status": "ok", "data": list(models)}).encode())

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                requests.append({"path": self.path, **json.loads(body)})
                status, reply = queue.pop(0)
                self.send_response(status)
                self.end_headers()
                self.wfile.write(json.dumps(reply).encode())

            def log_message(self, format: str, *args: object) -> None:
                pass

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return LocalVLM(f"http://127.0.0.1:{server.server_port}/", timeout_s=5), requests

    yield _start
    for server in servers:
        server.shutdown()
        server.server_close()


def test_ask_sends_images_then_prompt_and_schema(serve: Serve) -> None:
    vlm, requests = serve(_reply('{"title": "Autoscaling"}'))
    assert vlm.ask("Describe", _Scene, images=[b"one", b"two"]) == _Scene(title="Autoscaling")
    [request] = requests
    assert request["path"] == "/v1/chat/completions"
    parts = request["messages"][0]["content"]
    assert [p["type"] for p in parts] == ["image_url", "image_url", "text"]
    assert parts[0]["image_url"]["url"] == "data:image/jpeg;base64,b25l"
    assert request["response_format"]["json_schema"]["schema"] == _Scene.model_json_schema()
    assert request["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize("bad", [_reply("{}"), _reply('{"title": "x"}', "length")])
def test_ask_retries_an_unusable_reply(serve: Serve, bad: tuple[int, dict[str, Any]]) -> None:
    vlm, requests = serve(bad, _reply('{"title": "ok"}'))
    assert vlm.ask("Describe", _Scene).title == "ok"
    assert len(requests) == 2


def test_ask_gives_up_after_the_last_attempt(serve: Serve) -> None:
    vlm, _ = serve(_reply("not json"), _reply("still not"))
    with pytest.raises(VLMError, match="did not match _Scene"):
        vlm.ask("Describe", _Scene)


def test_server_errors_are_reported(serve: Serve) -> None:
    vlm, _ = serve((500, {"error": "image input is not supported"}))
    with pytest.raises(VLMError, match="HTTP 500.*image input is not supported"):
        vlm.ask("Describe", _Scene)


def test_unexpected_reply_shape(serve: Serve) -> None:
    vlm, _ = serve((200, {"choices": []}))
    with pytest.raises(VLMError, match="unexpected reply"):
        vlm.ask("Describe", _Scene)


def test_check_asks_for_server_health(serve: Serve) -> None:
    vlm, requests = serve()
    vlm.check()
    assert {r["path"] for r in requests} == {"/health"}


def test_served_model_is_the_servers_own_name(serve: Serve) -> None:
    vlm, _ = serve(models=[{"id": "/models/Qwen4-Q4-00001-of-00002.gguf"}])
    assert vlm.served_model() == "Qwen4-Q4"
    several, _ = serve(models=[{"id": "org/one"}, {"id": "org/two"}])
    assert several.served_model() == "default"
    assert LocalVLM(model="org/two").served_model() == "org/two"
    assert LocalVLM("http://127.0.0.1:9").served_model() == "default"


def test_no_server_running() -> None:
    vlm = LocalVLM("http://127.0.0.1:9", timeout_s=2)
    with pytest.raises(VLMError, match="is llama-server or"):
        vlm.ask("Describe", _Scene)
    with pytest.raises(VLMError, match="is llama-server or"):
        vlm.check()


def test_rejects_non_http_url() -> None:
    with pytest.raises(ValueError, match="must start with http"):
        LocalVLM("file:///etc/passwd")
