"""Minimal local-only client for the Ollama HTTP API."""

from __future__ import annotations

import ipaddress
import json
from typing import Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

MAX_RESPONSE_BYTES = 8 * 1024 * 1024


def _local_base_url(endpoint: str) -> str:
    parsed = urlsplit(endpoint.strip())
    if parsed.scheme != "http" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Ollama endpoint must be a local HTTP URL, such as http://127.0.0.1:11434.")
    hostname = parsed.hostname.lower()
    is_loopback = hostname == "localhost"
    try:
        is_loopback = is_loopback or ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        pass
    if not is_loopback:
        raise ValueError("For local-only operation, connect to Ollama through localhost or a loopback IP.")
    if parsed.query or parsed.fragment:
        raise ValueError("Ollama endpoint cannot include a query string or fragment.")
    return endpoint.strip().rstrip("/")


def _request_json(endpoint: str, route: str, payload: dict[str, object] | None = None, timeout: float = 5.0) -> dict[str, object]:
    base = _local_base_url(endpoint)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = Request(f"{base}{route}", data=data, headers={"Content-Type": "application/json"} if data else {}, method="POST" if data else "GET")
    try:
        # Bypass configured HTTP proxies so local prompts cannot leave the host.
        with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except HTTPError as error:
        raise RuntimeError(f"Ollama returned HTTP {error.code}.") from error
    except URLError as error:
        raise RuntimeError(f"Could not reach local Ollama: {error.reason}") from error
    if len(raw) > MAX_RESPONSE_BYTES:
        raise RuntimeError("Ollama response exceeded the 8 MiB safety limit.")
    try:
        result = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("Ollama returned an invalid JSON response.") from error
    if not isinstance(result, dict):
        raise RuntimeError("Ollama returned an unexpected response shape.")
    return result


def list_models(endpoint: str = "http://127.0.0.1:11434") -> list[dict[str, object]]:
    """Return all locally installed models advertised by Ollama."""
    result = _request_json(endpoint, "/api/tags")
    models = result.get("models")
    if not isinstance(models, list):
        raise RuntimeError("Ollama model response did not include a models list.")
    return [model for model in models if isinstance(model, dict) and isinstance(model.get("name"), str)]


def list_running_models(endpoint: str = "http://127.0.0.1:11434") -> list[dict[str, object]]:
    """Return Ollama's current in-memory model residency report."""
    result = _request_json(endpoint, "/api/ps")
    models = result.get("models")
    if not isinstance(models, list):
        raise RuntimeError("Ollama running-model response did not include a models list.")
    return [model for model in models if isinstance(model, dict) and isinstance(model.get("name"), str)]


def chat_stream(endpoint: str, model: str, prompt: str, timeout: float = 300.0) -> Iterator[str]:
    """Yield response text as NDJSON events arrive from a local model."""
    if not model:
        raise ValueError("Select an Ollama model first.")
    if not prompt.strip():
        raise ValueError("Enter a prompt first.")
    if len(prompt) > 16_000:
        raise ValueError("Prompt is over the 16,000 character limit.")
    base = _local_base_url(endpoint)
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": True, "options": {"num_predict": 1024}}
    request = Request(f"{base}/api/chat", data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    try:
        response = build_opener(ProxyHandler({})).open(request, timeout=timeout)
    except HTTPError as error:
        raise RuntimeError(f"Ollama returned HTTP {error.code}.") from error
    except URLError as error:
        raise RuntimeError(f"Could not reach local Ollama: {error.reason}") from error

    total_bytes = 0
    with response:
        for raw_line in response:
            total_bytes += len(raw_line)
            if total_bytes > MAX_RESPONSE_BYTES:
                raise RuntimeError("Ollama response exceeded the 8 MiB safety limit.")
            if not raw_line.strip():
                continue
            try:
                event = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise RuntimeError("Ollama returned an invalid streaming response.") from error
            if not isinstance(event, dict):
                raise RuntimeError("Ollama returned an unexpected streaming response shape.")
            if event.get("error"):
                raise RuntimeError(f"Ollama error: {event['error']}")
            message = event.get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                yield message["content"]
            if event.get("done") is True:
                break
