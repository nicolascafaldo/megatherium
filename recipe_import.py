"""Static, non-executing import of supported fine-tuning recipe settings."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

FIELD_ALIASES = {
    "model": {"model", "model_id", "model_name", "model_name_or_path", "pretrained_model_name_or_path", "base_model", "base_model_name_or_path", "MODEL_ID", "MODEL_NAME"},
    "dataset": {"dataset", "dataset_id", "dataset_name", "DATASET_ID", "DATASET_NAME"},
    "sequence_length": {"sequence_length", "max_seq_length", "max_length", "MAX_SEQ_LENGTH"},
    "lora_rank": {"r", "lora_r", "rank"},
    "lora_alpha": {"lora_alpha", "alpha"},
    "target_modules": {"target_modules"},
    "lora_dropout": {"lora_dropout", "dropout"},
    "learning_rate": {"learning_rate", "lr"},
    "micro_batch_size": {"micro_batch_size", "per_device_train_batch_size", "batch_size"},
    "gradient_accumulation_steps": {"gradient_accumulation_steps"},
    "epochs": {"num_train_epochs", "epochs"},
    "fp16": {"fp16"},
    "bf16": {"bf16"},
    "gradient_checkpointing": {"gradient_checkpointing"},
    "output_dir": {"output_dir", "OUTPUT_DIR"},
    "optimizer": {"optim", "optimizer"},
    "scheduler": {"lr_scheduler_type", "scheduler"},
    "warmup_ratio": {"warmup_ratio"},
}
ALIAS_TO_FIELD = {alias: field for field, aliases in FIELD_ALIASES.items() for alias in aliases}
RECOGNIZED_CALLS = {"LoraConfig", "SFTConfig", "SFTTrainer", "TrainingArguments", "from_pretrained", "load_dataset"}
MAX_SOURCE_BYTES = 5 * 1024 * 1024
MAX_UNMAPPED = 80


def _call_name(node: ast.Call) -> str:
    function = node.func
    if isinstance(function, ast.Name):
        return function.id
    if isinstance(function, ast.Attribute):
        return function.attr
    return "<dynamic-call>"


def _literal(node: ast.AST) -> tuple[bool, Any]:
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False, None
    if not _is_json_value(value):
        return False, None
    return True, value


def _is_json_value(value: Any) -> bool:
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, (list, tuple)):
        return all(_is_json_value(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and _is_json_value(item) for key, item in value.items())
    return False


def _source_cells(path: Path) -> tuple[str, list[str]]:
    raw = path.read_bytes()
    if len(raw) > MAX_SOURCE_BYTES:
        raise ValueError("Recipe source is over the 5 MiB import limit.")
    if path.suffix.lower() == ".ipynb":
        notebook = json.loads(raw.decode("utf-8"))
        if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
            raise ValueError("Notebook does not contain a cells array.")
        cells: list[str] = []
        for cell in notebook["cells"]:
            if isinstance(cell, dict) and cell.get("cell_type") == "code":
                source = cell.get("source", "")
                cells.append("".join(source) if isinstance(source, list) else str(source))
        return hashlib.sha256(raw).hexdigest(), cells
    return hashlib.sha256(raw).hexdigest(), [raw.decode("utf-8")]


def _python_recipe(path: Path, digest: str, cells: list[str]) -> dict[str, Any]:
    settings: dict[str, Any] = {}
    unmapped: set[str] = set()
    dynamic: set[str] = set()
    parsed_cells = 0
    for cell_index, source in enumerate(cells, start=1):
        try:
            tree = ast.parse(source, filename=f"{path.name}:cell-{cell_index}")
        except SyntaxError as error:
            unmapped.add(f"cell {cell_index}: syntax error at line {error.lineno or '?'}")
            continue
        parsed_cells += 1
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                value_node = node.value
                if value_node is None:
                    continue
                for target in targets:
                    if isinstance(target, ast.Name) and target.id in ALIAS_TO_FIELD:
                        field = ALIAS_TO_FIELD[target.id]
                        known, value = _literal(value_node)
                        if known:
                            settings[field] = value
                        else:
                            dynamic.add(f"assignment {target.id}")
            elif isinstance(node, ast.Call):
                call_name = _call_name(node)
                if call_name not in RECOGNIZED_CALLS:
                    continue
                if call_name == "load_dataset" and node.args:
                    known, value = _literal(node.args[0])
                    if known and isinstance(value, str):
                        settings["dataset"] = value
                    else:
                        dynamic.add("load_dataset positional path")
                if call_name == "from_pretrained" and node.args:
                    known, value = _literal(node.args[0])
                    if known and isinstance(value, str):
                        settings["model"] = value
                    else:
                        dynamic.add("from_pretrained positional model")
                for keyword in node.keywords:
                    if keyword.arg is None:
                        unmapped.add(f"{call_name}(**dynamic_kwargs)")
                        continue
                    field = ALIAS_TO_FIELD.get(keyword.arg)
                    if call_name == "load_dataset" and keyword.arg == "path":
                        field = "dataset"
                    known, value = _literal(keyword.value)
                    if field:
                        if known:
                            settings[field] = value
                        else:
                            dynamic.add(f"{call_name}.{keyword.arg}")
                    else:
                        unmapped.add(f"{call_name}.{keyword.arg}")

    return {
        "format": "megatherium.recipe",
        "version": 1,
        "settings": settings,
        "unmapped_fields": sorted(unmapped)[:MAX_UNMAPPED],
        "dynamic_values": sorted(dynamic)[:MAX_UNMAPPED],
        "source": {
            "path": str(path.resolve()),
            "sha256": digest,
            "kind": "jupyter_notebook" if path.suffix.lower() == ".ipynb" else "python_script",
            "imported_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "parsed_cells": parsed_cells,
        },
        "import_mode": "static_ast_only_never_executed",
    }


def _json_recipe(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if len(raw) > MAX_SOURCE_BYTES:
        raise ValueError("Recipe source is over the 5 MiB import limit.")
    document = json.loads(raw.decode("utf-8"))
    if not isinstance(document, dict):
        raise ValueError("Recipe JSON must contain an object.")
    digest = hashlib.sha256(raw).hexdigest()
    settings: dict[str, Any] = {}
    unmapped: set[str] = set()
    conflicts: set[str] = set()

    def record_setting(name: str, value: Any, location: str) -> None:
        field = name if name in FIELD_ALIASES else ALIAS_TO_FIELD.get(name)
        if field is None:
            unmapped.add(location)
            return
        if not _is_json_value(value):
            unmapped.add(f"{location} (unsupported value type)")
            return
        if field in settings and settings[field] != value:
            conflicts.add(field)
        settings[field] = value

    if document.get("format") == "megatherium.recipe":
        if document.get("version") != 1:
            raise ValueError("This Megatherium recipe version is not supported.")
        input_settings = document.get("settings")
        if not isinstance(input_settings, dict):
            raise ValueError("Megatherium recipe needs a settings object.")
        for key, value in input_settings.items():
            record_setting(str(key), value, f"settings.{key}")
        inherited_unmapped = document.get("unmapped_fields", [])
        if isinstance(inherited_unmapped, list):
            unmapped.update(str(item) for item in inherited_unmapped)
        for key in set(document) - {"format", "version", "settings", "source", "unmapped_fields", "dynamic_values", "conflicts"}:
            unmapped.add(f"recipe.{key}")
    else:
        def walk(value: Any, location: str = "") -> None:
            if not isinstance(value, dict):
                return
            for key, item in value.items():
                name = str(key)
                field_location = f"{location}.{name}" if location else name
                if isinstance(item, dict):
                    if name not in {"model", "dataset"}:
                        walk(item, field_location)
                    else:
                        unmapped.add(field_location)
                    continue
                if field_location.count(".") > 2:
                    continue
                record_setting(name, item, field_location)
        walk(document)

    return {
        "format": "megatherium.recipe",
        "version": 1,
        "settings": settings,
        "unmapped_fields": sorted(unmapped)[:MAX_UNMAPPED],
        "dynamic_values": [],
        "conflicts": sorted(conflicts),
        "source": {
            "path": str(path.resolve()),
            "sha256": digest,
            "kind": "megatherium_recipe_json" if document.get("format") == "megatherium.recipe" else "declarative_json_config",
            "upstream_source": document.get("source") if document.get("format") == "megatherium.recipe" else None,
            "imported_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        },
        "import_mode": "declarative_json_only_never_executed",
    }


def import_recipe(path: str | Path) -> dict[str, Any]:
    """Extract supported settings from declarative JSON or Python source."""
    source = Path(path)
    if source.suffix.lower() == ".json":
        return _json_recipe(source)
    if source.suffix.lower() not in {".py", ".ipynb"}:
        raise ValueError("Recipe import supports .json, .py, and .ipynb files.")
    digest, cells = _source_cells(source)
    return _python_recipe(source, digest, cells)
