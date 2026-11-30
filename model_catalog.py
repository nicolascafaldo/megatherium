"""Search public Hugging Face text-generation checkpoints without extra packages."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Any

USER_AGENT = "Megatherium/0.1 model-search"
TOKENIZER_FILES = {"tokenizer.json", "tokenizer.model", "spiece.model", "vocab.json"}


def search_hf_models(query: str, limit: int = 20) -> list[dict[str, Any]]:
    """Return public text-generation repositories with config, weights, and tokenizer files."""
    query = query.strip()
    if not query:
        raise ValueError("Enter a model name or family to search for")
    params = [
        ("search", query),
        ("pipeline_tag", "text-generation"),
        ("gated", "false"),
        ("sort", "downloads"),
        ("limit", str(max(1, min(limit, 50)))),
        ("expand[]", "downloads"),
        ("expand[]", "likes"),
        ("expand[]", "siblings"),
        ("expand[]", "tags"),
    ]
    url = "https://huggingface.co/api/models?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = response.read(8 * 1024 * 1024 + 1)
    if len(payload) > 8 * 1024 * 1024:
        raise RuntimeError("Hugging Face returned an unexpectedly large search response")
    records = json.loads(payload.decode("utf-8"))
    if not isinstance(records, list):
        raise RuntimeError("Hugging Face returned an unexpected search response")

    results: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        repo_id = record.get("id") or record.get("modelId")
        if not isinstance(repo_id, str):
            continue
        siblings = record.get("siblings") or []
        filenames = {
            str(item.get("rfilename") or item.get("path") or "").rsplit("/", 1)[-1].lower()
            for item in siblings if isinstance(item, dict)
        }
        has_tokenizer = bool(filenames & TOKENIZER_FILES)
        has_config = "config.json" in filenames
        has_weights = any(name.endswith((".safetensors", ".bin")) for name in filenames)
        if not (has_tokenizer and has_config and has_weights):
            continue
        tags = record.get("tags") or []
        license_tag = next((tag.split(":", 1)[1] for tag in tags if isinstance(tag, str) and tag.startswith("license:")), "license not listed")
        results.append({
            "id": repo_id,
            "downloads": int(record.get("downloads") or 0),
            "likes": int(record.get("likes") or 0),
            "license": license_tag,
            "gated": record.get("gated", False),
            "files": len(filenames),
            "has_tokenizer": has_tokenizer,
            "has_config": has_config,
            "has_weights": has_weights,
        })
    return results
