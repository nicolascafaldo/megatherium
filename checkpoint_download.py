"""Small, dependency-free downloader for Megatherium's public starter models."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Callable

ProgressCallback = Callable[[str, int, int], None]
CHUNK_SIZE = 1024 * 1024
USER_AGENT = "Megatherium/0.1 checkpoint-installer"


def _request(url: str, headers: dict[str, str] | None = None) -> urllib.request.Request:
    request_headers = {"User-Agent": USER_AGENT}
    if headers:
        request_headers.update(headers)
    return urllib.request.Request(url, headers=request_headers)


def _repo_files(repo_id: str) -> list[dict[str, object]]:
    encoded_repo = urllib.parse.quote(repo_id, safe="/")
    url = f"https://huggingface.co/api/models/{encoded_repo}/tree/main?recursive=true&expand=true&limit=100"
    files: list[dict[str, object]] = []
    visited: set[str] = set()
    while url and url not in visited:
        visited.add(url)
        with urllib.request.urlopen(_request(url), timeout=45) as response:
            entries = json.loads(response.read().decode("utf-8"))
            if not isinstance(entries, list):
                raise RuntimeError("Hugging Face returned an unexpected file listing")
            files.extend(item for item in entries if isinstance(item, dict) and item.get("type") == "file")
            link_header = response.headers.get("Link", "")
            next_url = next((match.group(1) for match in re.finditer(r'<([^>]+)>\s*;\s*rel="next"', link_header)), None)
            url = next_url or ""
    if not files:
        raise RuntimeError("No downloadable files were found in the selected repository")
    return files


def _safe_relative_path(value: object) -> Path:
    if not isinstance(value, str) or "\\" in value:
        raise RuntimeError("Hugging Face returned an unsafe file path")
    relative = PurePosixPath(value)
    if relative.is_absolute() or not relative.parts or any(part in {"", ".", ".."} for part in relative.parts):
        raise RuntimeError("Hugging Face returned an unsafe file path")
    return Path(*relative.parts)


def _download_file(
    repo_id: str,
    path: str,
    destination: Path,
    expected_size: int | None,
    progress: ProgressCallback,
    completed_bytes: int,
    total_bytes: int,
) -> None:
    relative_url = urllib.parse.quote(path, safe="/")
    encoded_repo = urllib.parse.quote(repo_id, safe="/")
    url = f"https://huggingface.co/{encoded_repo}/resolve/main/{relative_url}?download=true"
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    existing = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing else {}
    try:
        response = urllib.request.urlopen(_request(url, headers), timeout=60)
    except urllib.error.HTTPError as error:
        if existing and error.code == 416:
            if expected_size is None or existing == expected_size:
                os.replace(partial, destination)
                return
        raise
    with response:
        append = existing > 0 and response.status == 206
        mode = "ab" if append else "wb"
        written = existing if append else 0
        with partial.open(mode) as output:
            while chunk := response.read(CHUNK_SIZE):
                output.write(chunk)
                written += len(chunk)
                progress(path, completed_bytes + written, total_bytes)
        if expected_size is not None and written != expected_size:
            raise RuntimeError(f"Incomplete download for {path}: expected {expected_size} bytes, received {written}")
    os.replace(partial, destination)


def download_repository(repo_id: str, destination: Path, progress: ProgressCallback) -> None:
    """Download a public Hub model snapshot, resuming interrupted files."""
    entries = _repo_files(repo_id)
    total_bytes = sum(max(0, int(entry.get("size", 0))) for entry in entries)
    completed_bytes = 0
    for entry in entries:
        remote_path = entry.get("path")
        relative = _safe_relative_path(remote_path)
        if not isinstance(remote_path, str):
            raise RuntimeError("Hugging Face returned a file without a path")
        local_path = destination / relative
        expected = entry.get("size")
        expected_size = int(expected) if isinstance(expected, (int, float)) and expected >= 0 else None
        if local_path.is_file() and (expected_size is None or local_path.stat().st_size == expected_size):
            completed_bytes += local_path.stat().st_size
            progress(remote_path, completed_bytes, total_bytes)
            continue
        progress(remote_path, completed_bytes, total_bytes)
        _download_file(repo_id, remote_path, local_path, expected_size, progress, completed_bytes, total_bytes)
        completed_bytes += local_path.stat().st_size
        progress(remote_path, completed_bytes, total_bytes)
