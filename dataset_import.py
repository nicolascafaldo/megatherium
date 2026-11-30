"""Dependency-free, streaming readers for local training datasets."""

from __future__ import annotations

import codecs
import csv
import hashlib
import json
import os
import selectors
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

SUPPORTED_ROLES = {"system", "developer", "user", "assistant"}
TEXT_EXTENSIONS = {".txt", ".text", ".log", ".md", ".rst", ".py", ".js", ".jsx", ".ts", ".tsx", ".c", ".h", ".cpp", ".hpp", ".rs", ".go", ".java", ".sh", ".html", ".css", ".sql", ".yaml", ".yml", ".toml", ".ini", ".xml"}
TABLE_EXTENSIONS = {".csv", ".tsv"}
PDF_EXTENSIONS = {".pdf"}
MAX_JSON_BYTES = 32 * 1024 * 1024
TEXT_CHUNK_CHARS = 4096


def _normalize_record(record: Any) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Return a canonical record, detected source schema, and optional issue."""
    if not isinstance(record, dict):
        return None, None, "expected a JSON object"

    if "messages" in record:
        if set(record) != {"messages"} or not isinstance(record["messages"], list):
            return None, None, "expected an object containing only a messages array"
        messages: list[dict[str, str]] = []
        for index, message in enumerate(record["messages"], start=1):
            if not isinstance(message, dict):
                return None, None, f"message {index} must be an object"
            if set(message) != {"role", "content"}:
                fields = ", ".join(sorted(set(message) - {"role", "content"})) or "missing role/content"
                return None, None, f"message {index} has unsupported fields: {fields}"
            role, content = message.get("role"), message.get("content")
            if not isinstance(role, str) or role not in SUPPORTED_ROLES:
                return None, None, f"message {index} has unsupported role {role!r}"
            if not isinstance(content, str):
                return None, None, f"message {index} has non-text content (multimodal payloads are not supported yet)"
            messages.append({"role": role, "content": content})
        if not messages or not any(message["role"] == "assistant" for message in messages):
            return None, None, "conversation needs at least one assistant message"
        return {"messages": messages}, "chat", None

    if "instruction" in record and "output" in record:
        allowed = {"instruction", "input", "output"}
        extra = set(record) - allowed
        if extra:
            return None, None, f"unsupported instruction fields: {', '.join(sorted(extra))}"
        instruction, extra_input, answer = record.get("instruction"), record.get("input", ""), record.get("output")
        if not all(isinstance(value, str) for value in (instruction, extra_input, answer)):
            return None, None, "instruction, input, and output values must be text"
        prompt = instruction + (f"\n\n{extra_input}" if extra_input else "")
        return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]}, "instruction_output", None

    if "prompt" in record and "completion" in record:
        if set(record) != {"prompt", "completion"}:
            extra = set(record) - {"prompt", "completion"}
            return None, None, f"unsupported prompt/completion fields: {', '.join(sorted(extra))}"
        prompt, completion = record.get("prompt"), record.get("completion")
        if not isinstance(prompt, str) or not isinstance(completion, str):
            return None, None, "prompt and completion values must be text"
        return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": completion}]}, "prompt_completion", None

    text_key = "text" if "text" in record else "code" if "code" in record else None
    if text_key:
        if set(record) != {text_key}:
            extra = set(record) - {text_key}
            return None, None, f"unsupported {text_key} record fields: {', '.join(sorted(extra))}"
        text = record.get(text_key)
        if not isinstance(text, str) or not text.strip():
            return None, None, f"{text_key} value must be non-empty text"
        return {"text": text}, "text", None

    return None, None, "unrecognized schema; expected messages, instruction/output, prompt/completion, text, or code"


def inspect_jsonl(path: str | Path, sample_limit: int = 3, issue_limit: int = 12) -> dict[str, Any]:
    """Stream and validate common chat, instruction, and text JSONL schemas."""
    source = Path(path)
    valid = 0
    total = 0
    errors: list[str] = []
    samples: list[dict[str, Any]] = []
    schema: str | None = None

    def issue(message: str) -> None:
        if len(errors) < issue_limit:
            errors.append(message)

    with source.open("rb") as stream:
        for line_number, raw in enumerate(stream, start=1):
            if not raw.strip():
                continue
            total += 1
            try:
                raw_line = raw.decode("utf-8-sig" if line_number == 1 else "utf-8")
                record = json.loads(raw_line)
            except UnicodeDecodeError:
                issue(f"Line {line_number}: invalid UTF-8 encoding.")
                continue
            except json.JSONDecodeError as error:
                issue(f"Line {line_number}: invalid JSON ({error.msg}).")
                continue
            normalized, record_schema, problem = _normalize_record(record)
            if not problem and schema is not None and record_schema != schema:
                problem = f"schema differs from earlier records ({record_schema}; expected {schema})"
            if problem:
                issue(f"Line {line_number}: {problem}.")
                continue
            schema = record_schema
            valid += 1
            if len(samples) < sample_limit:
                samples.append(normalized)

    return {
        "path": str(source),
        "schema": schema,
        "total_records": total,
        "valid_records": valid,
        "invalid_records": total - valid,
        "issues": errors,
        "issues_truncated": max(total - valid - len(errors), 0),
        "samples": samples,
    }


def _read_json_records(path: Path) -> list[Any]:
    size = path.stat().st_size
    if size > MAX_JSON_BYTES:
        raise ValueError(f"JSON file exceeds the {MAX_JSON_BYTES // (1024 * 1024)} MiB safety limit; use JSONL for large datasets.")
    with path.open("r", encoding="utf-8-sig") as stream:
        document = json.load(stream)
    if isinstance(document, list):
        return document
    if isinstance(document, dict):
        for key in ("data", "records", "examples"):
            if key in document:
                if not isinstance(document[key], list):
                    raise ValueError(f"JSON {key!r} field must contain an array.")
                return document[key]
        return [document]
    raise ValueError("JSON dataset must be an object, an array, or an object wrapping an array in data/records/examples.")


def inspect_json(path: str | Path, sample_limit: int = 3, issue_limit: int = 12) -> dict[str, Any]:
    """Inspect a bounded-size JSON document using the supported record schemas."""
    source = Path(path)
    rows = _read_json_records(source)
    samples: list[dict[str, Any]] = []
    issues: list[str] = []
    schema: str | None = None
    valid = 0
    for index, record in enumerate(rows, start=1):
        normalized, record_schema, problem = _normalize_record(record)
        if not problem and schema is not None and record_schema != schema:
            problem = f"schema differs from earlier records ({record_schema}; expected {schema})"
        if problem:
            if len(issues) < issue_limit:
                issues.append(f"Record {index}: {problem}.")
            continue
        schema = record_schema
        valid += 1
        if len(samples) < sample_limit:
            samples.append(normalized)
    return {
        "path": str(source), "schema": schema, "total_records": len(rows),
        "valid_records": valid, "invalid_records": len(rows) - valid,
        "issues": issues, "issues_truncated": max(len(rows) - valid - len(issues), 0),
        "samples": samples,
    }


def prepare_jsonl(path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Write canonical JSONL and a provenance manifest without loading all rows.

    Invalid or mixed-schema records are excluded and counted. The source is
    untouched. Output and manifest are atomically renamed after each is ready.
    """
    source = Path(path)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"{source.stem}-prepared-{uuid4().hex[:8]}.jsonl"
    manifest_path = output.with_suffix(".manifest.json")
    source_hash = hashlib.sha256()
    output_hash = hashlib.sha256()
    valid = total = 0
    schema: str | None = None
    invalid_lines: list[str] = []
    fd, temporary_name = tempfile.mkstemp(prefix=".megatherium-", suffix=".tmp", dir=directory)
    temporary = Path(temporary_name)
    manifest_tmp: Path | None = None
    output_created = False
    try:
        with os.fdopen(fd, "wb") as target, source.open("rb") as input_file:
            for line_number, raw in enumerate(input_file, start=1):
                source_hash.update(raw)
                if not raw.strip():
                    continue
                total += 1
                try:
                    text = raw.decode("utf-8-sig" if line_number == 1 else "utf-8")
                    record = json.loads(text)
                    normalized, record_schema, problem = _normalize_record(record)
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    problem, normalized, record_schema = f"invalid UTF-8/JSON ({error})", None, None
                if not problem and schema is not None and record_schema != schema:
                    problem = f"schema differs from earlier records ({record_schema}; expected {schema})"
                if problem:
                    if len(invalid_lines) < 100:
                        invalid_lines.append(f"Line {line_number}: {problem}.")
                    continue
                schema = record_schema
                encoded = (json.dumps(normalized, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                target.write(encoded)
                output_hash.update(encoded)
                valid += 1
            target.flush()
            os.fsync(target.fileno())
        if valid == 0:
            raise ValueError("No valid records were found; no prepared dataset was created.")
        os.replace(temporary, output)
        output_created = True
        manifest = {
            "format_version": 1,
            "dataset_format": "megatherium_chat_jsonl" if schema in {"chat", "instruction_output", "prompt_completion"} else "megatherium_text_jsonl",
            "source_schema": schema,
            "source_path": str(source.resolve()),
            "source_sha256": source_hash.hexdigest(),
            "prepared_path": str(output.resolve()),
            "prepared_sha256": output_hash.hexdigest(),
            "total_records": total,
            "valid_records": valid,
            "excluded_records": total - valid,
            "invalid_examples": invalid_lines,
            "parser": "megatherium.dataset_import/2",
        }
        manifest_tmp = directory / f".{manifest_path.name}.{uuid4().hex}.tmp"
        with manifest_tmp.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(manifest_tmp, manifest_path)
        return manifest
    except Exception:
        temporary.unlink(missing_ok=True)
        if manifest_tmp:
            manifest_tmp.unlink(missing_ok=True)
        if output_created:
            output.unlink(missing_ok=True)
        raise


def prepare_json(path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Convert a bounded JSON dataset to canonical JSONL with provenance."""
    source = Path(path)
    source_hash = hashlib.sha256()
    with source.open("rb") as source_bytes:
        for block in iter(lambda: source_bytes.read(1024 * 1024), b""):
            source_hash.update(block)
    rows = _read_json_records(source)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"{source.stem}-prepared-{uuid4().hex[:8]}.jsonl"
    manifest_path = output.with_suffix(".manifest.json")
    output_hash = hashlib.sha256()
    valid = 0
    schema: str | None = None
    invalid_rows: list[str] = []
    fd, temporary_name = tempfile.mkstemp(prefix=".megatherium-", suffix=".tmp", dir=directory)
    temporary = Path(temporary_name)
    manifest_tmp: Path | None = None
    output_created = False
    try:
        with os.fdopen(fd, "wb") as target:
            for index, record in enumerate(rows, start=1):
                normalized, record_schema, problem = _normalize_record(record)
                if not problem and schema is not None and record_schema != schema:
                    problem = f"schema differs from earlier records ({record_schema}; expected {schema})"
                if problem:
                    if len(invalid_rows) < 100:
                        invalid_rows.append(f"Record {index}: {problem}.")
                    continue
                schema = record_schema
                encoded = (json.dumps(normalized, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                target.write(encoded)
                output_hash.update(encoded)
                valid += 1
            target.flush()
            os.fsync(target.fileno())
        current_hash = hashlib.sha256()
        with source.open("rb") as source_bytes:
            for block in iter(lambda: source_bytes.read(1024 * 1024), b""):
                current_hash.update(block)
        if current_hash.digest() != source_hash.digest():
            raise ValueError("The source file changed during preparation; inspect it again and retry.")
        if valid == 0:
            raise ValueError("No valid records were found; no prepared dataset was created.")
        os.replace(temporary, output)
        output_created = True
        manifest = {
            "format_version": 1,
            "dataset_format": "megatherium_chat_jsonl" if schema in {"chat", "instruction_output", "prompt_completion"} else "megatherium_text_jsonl",
            "source_schema": schema,
            "source_path": str(source.resolve()),
            "source_sha256": source_hash.hexdigest(),
            "prepared_path": str(output.resolve()),
            "prepared_sha256": output_hash.hexdigest(),
            "total_records": len(rows),
            "valid_records": valid,
            "excluded_records": len(rows) - valid,
            "invalid_examples": invalid_rows,
            "parser": "megatherium.dataset_import/1",
        }
        manifest_tmp = directory / f".{manifest_path.name}.{uuid4().hex}.tmp"
        with manifest_tmp.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(manifest_tmp, manifest_path)
        return manifest
    except Exception:
        temporary.unlink(missing_ok=True)
        if manifest_tmp:
            manifest_tmp.unlink(missing_ok=True)
        if output_created:
            output.unlink(missing_ok=True)
        raise


def _iter_pdf_chunks(path: Path):
    """Stream Poppler text extraction through a bounded pipe buffer."""
    executable = shutil.which("pdftotext")
    if not executable:
        raise ValueError("PDF text import requires Poppler's pdftotext command. Install Poppler, then retry.")
    process = subprocess.Popen(
        [executable, "-layout", str(path.resolve()), "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if process.stdout is None:
        process.kill()
        raise RuntimeError("Could not open PDF extractor output.")
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    os.set_blocking(process.stdout.fileno(), False)
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    buffer = ""
    deadline = time.monotonic() + 120
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("PDF text extraction exceeded the 120 second limit.")
            events = selector.select(min(remaining, 1.0))
            if not events:
                if process.poll() is not None:
                    break
                continue
            block = os.read(process.stdout.fileno(), 8192)
            if not block:
                break
            buffer += decoder.decode(block)
            while len(buffer) >= TEXT_CHUNK_CHARS:
                yield buffer[:TEXT_CHUNK_CHARS]
                buffer = buffer[TEXT_CHUNK_CHARS:]
        buffer += decoder.decode(b"", final=True)
        while len(buffer) >= TEXT_CHUNK_CHARS:
            yield buffer[:TEXT_CHUNK_CHARS]
            buffer = buffer[TEXT_CHUNK_CHARS:]
        if buffer:
            yield buffer
        try:
            return_code = process.wait(timeout=2)
        except subprocess.TimeoutExpired as error:
            raise TimeoutError("PDF extractor did not exit after closing its output stream.") from error
        if return_code != 0:
            raise ValueError("Poppler could not extract text from this PDF.")
    finally:
        selector.close()
        process.stdout.close()
        if process.poll() is None:
            process.kill()
            process.wait()


def _iter_text_chunks(path: Path):
    if path.suffix.lower() == ".pdf":
        yield from _iter_pdf_chunks(path)
        return
    with path.open("r", encoding="utf-8-sig") as stream:
        while chunk := stream.read(TEXT_CHUNK_CHARS):
            yield chunk


def inspect_text(path: str | Path, sample_limit: int = 3) -> dict[str, Any]:
    """Inspect plain text, Markdown, or source code as bounded text chunks."""
    source = Path(path)
    total = 0
    samples: list[dict[str, str]] = []
    for chunk in _iter_text_chunks(source):
        if not chunk.strip():
            continue
        total += 1
        if len(samples) < sample_limit:
            samples.append({"text": chunk})
    return {
        "path": str(source),
        "schema": "pdf_text" if source.suffix.lower() == ".pdf" else "text",
        "total_records": total,
        "valid_records": total,
        "invalid_records": 0,
        "issues": [],
        "issues_truncated": 0,
        "samples": samples,
    }


def _read_table_header(path: Path) -> list[str]:
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=delimiter)
        header = next(reader, None)
    if not header or any(not column.strip() for column in header):
        raise ValueError("CSV/TSV needs a header row with a name for every column.")
    if len(set(header)) != len(header):
        raise ValueError("CSV/TSV header names must be unique to map columns safely.")
    return header


def _mapped_table_record(row: dict[str | None, str | None], mapping: dict[str, str | None]) -> tuple[dict[str, Any] | None, str | None]:
    if None in row:
        return None, "row has more fields than the header"
    mode = mapping.get("mode")
    if mode == "text":
        raw = row.get(mapping.get("text", ""))
        if raw is None or not raw.strip():
            return None, "mapped text cell is empty"
        return {"text": raw}, None
    if mode == "prompt_completion":
        prompt = row.get(mapping.get("prompt", ""))
        completion = row.get(mapping.get("completion", ""))
        if prompt is None or completion is None or not prompt.strip() or not completion.strip():
            return None, "mapped prompt or completion cell is empty"
        return {"prompt": prompt, "completion": completion}, None
    if mode == "instruction_output":
        instruction = row.get(mapping.get("instruction", ""))
        output = row.get(mapping.get("output", ""))
        input_column = mapping.get("input")
        extra_input = row.get(input_column, "") if input_column else ""
        if instruction is None or output is None or not instruction.strip() or not output.strip() or extra_input is None:
            return None, "mapped instruction/output cell is empty"
        return {"instruction": instruction, "input": extra_input, "output": output}, None
    return None, "unknown CSV mapping mode"


def _validate_table_mapping(headers: list[str], mapping: dict[str, str | None]) -> None:
    mode = mapping.get("mode")
    if mode == "text":
        fields = [mapping.get("text")]
    elif mode == "prompt_completion":
        fields = [mapping.get("prompt"), mapping.get("completion")]
    elif mode == "instruction_output":
        fields = [mapping.get("instruction"), mapping.get("output")]
        if mapping.get("input"):
            fields.append(mapping["input"])
    else:
        raise ValueError("Choose a supported CSV task shape.")
    if any(not field or field not in headers for field in fields):
        raise ValueError("Choose valid input columns for the selected CSV mapping.")
    if len(fields) != len(set(fields)):
        raise ValueError("Map each task field to a different CSV column.")


def inspect_table(path: str | Path, mapping: dict[str, str | None] | None = None, sample_limit: int = 3, issue_limit: int = 12) -> dict[str, Any]:
    """Inspect a CSV/TSV header or validate rows using explicit column mapping."""
    source = Path(path)
    headers = _read_table_header(source)
    if mapping is None:
        return {"path": str(source), "schema": "table", "headers": headers, "mapping_required": True, "total_records": 0, "valid_records": 0, "invalid_records": 0, "issues": [], "issues_truncated": 0, "samples": []}
    _validate_table_mapping(headers, mapping)

    delimiter = "\t" if source.suffix.lower() == ".tsv" else ","
    total = valid = 0
    issues: list[str] = []
    samples: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        for row_number, row in enumerate(reader, start=2):
            total += 1
            record, problem = _mapped_table_record(row, mapping)
            normalized = record
            if not problem:
                normalized, schema, problem = _normalize_record(record)
            if problem:
                if len(issues) < issue_limit:
                    issues.append(f"Row {row_number}: {problem}.")
                continue
            valid += 1
            if len(samples) < sample_limit:
                samples.append(normalized)
    return {"path": str(source), "schema": schema if valid else None, "source_schema": mapping["mode"], "headers": headers, "mapping_required": False, "mapping": mapping, "total_records": total, "valid_records": valid, "invalid_records": total - valid, "issues": issues, "issues_truncated": max(total - valid - len(issues), 0), "samples": samples}


def prepare_table(path: str | Path, output_dir: str | Path, mapping: dict[str, str | None]) -> dict[str, Any]:
    """Prepare mapped CSV/TSV rows as canonical JSONL and record provenance."""
    source = Path(path)
    headers = _read_table_header(source)
    _validate_table_mapping(headers, mapping)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"{source.stem}-prepared-{uuid4().hex[:8]}.jsonl"
    manifest_path = output.with_suffix(".manifest.json")
    source_hash = hashlib.sha256()
    with source.open("rb") as source_bytes:
        for block in iter(lambda: source_bytes.read(1024 * 1024), b""):
            source_hash.update(block)
    output_hash = hashlib.sha256()
    valid = total = 0
    invalid_rows: list[str] = []
    delimiter = "\t" if source.suffix.lower() == ".tsv" else ","
    fd, temporary_name = tempfile.mkstemp(prefix=".megatherium-", suffix=".tmp", dir=directory)
    temporary = Path(temporary_name)
    manifest_tmp: Path | None = None
    output_created = False
    try:
        with os.fdopen(fd, "wb") as target, source.open("r", encoding="utf-8-sig", newline="") as table:
            reader = csv.DictReader(table, delimiter=delimiter)
            for row_number, row in enumerate(reader, start=2):
                total += 1
                record, problem = _mapped_table_record(row, mapping)
                normalized = record
                if not problem:
                    normalized, _schema, problem = _normalize_record(record)
                if problem:
                    if len(invalid_rows) < 100:
                        invalid_rows.append(f"Row {row_number}: {problem}.")
                    continue
                encoded = (json.dumps(normalized, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                target.write(encoded)
                output_hash.update(encoded)
                valid += 1
            target.flush()
            os.fsync(target.fileno())
        current_hash = hashlib.sha256()
        with source.open("rb") as source_bytes:
            for block in iter(lambda: source_bytes.read(1024 * 1024), b""):
                current_hash.update(block)
        if current_hash.digest() != source_hash.digest():
            raise ValueError("The source file changed during preparation; inspect it again and retry.")
        if valid == 0:
            raise ValueError("No valid rows were found; no prepared dataset was created.")
        os.replace(temporary, output)
        output_created = True
        manifest = {
            "format_version": 1,
            "dataset_format": "megatherium_text_jsonl" if mapping["mode"] == "text" else "megatherium_chat_jsonl",
            "source_schema": mapping["mode"],
            "source_path": str(source.resolve()),
            "source_sha256": source_hash.hexdigest(),
            "prepared_path": str(output.resolve()),
            "prepared_sha256": output_hash.hexdigest(),
            "total_records": total,
            "valid_records": valid,
            "excluded_records": total - valid,
            "column_mapping": mapping,
            "invalid_examples": invalid_rows,
            "parser": "megatherium.dataset_import/1",
        }
        manifest_tmp = directory / f".{manifest_path.name}.{uuid4().hex}.tmp"
        with manifest_tmp.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(manifest_tmp, manifest_path)
        return manifest
    except Exception:
        temporary.unlink(missing_ok=True)
        if manifest_tmp:
            manifest_tmp.unlink(missing_ok=True)
        if output_created:
            output.unlink(missing_ok=True)
        raise


def prepare_text(path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Convert a local text-like file into bounded canonical text JSONL."""
    source = Path(path)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"{source.stem}-prepared-{uuid4().hex[:8]}.jsonl"
    manifest_path = output.with_suffix(".manifest.json")
    source_hash = hashlib.sha256()
    with source.open("rb") as source_bytes:
        for block in iter(lambda: source_bytes.read(1024 * 1024), b""):
            source_hash.update(block)

    output_hash = hashlib.sha256()
    valid = 0
    fd, temporary_name = tempfile.mkstemp(prefix=".megatherium-", suffix=".tmp", dir=directory)
    temporary = Path(temporary_name)
    manifest_tmp: Path | None = None
    output_created = False
    try:
        with os.fdopen(fd, "wb") as target:
            for chunk in _iter_text_chunks(source):
                if not chunk.strip():
                    continue
                encoded = (json.dumps({"text": chunk}, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                target.write(encoded)
                output_hash.update(encoded)
                valid += 1
            target.flush()
            os.fsync(target.fileno())
        current_hash = hashlib.sha256()
        with source.open("rb") as source_bytes:
            for block in iter(lambda: source_bytes.read(1024 * 1024), b""):
                current_hash.update(block)
        if current_hash.digest() != source_hash.digest():
            raise ValueError("The source file changed during preparation; inspect it again and retry.")
        if valid == 0:
            raise ValueError("The file has no non-whitespace text to prepare.")
        os.replace(temporary, output)
        output_created = True
        manifest = {
            "format_version": 1,
            "dataset_format": "megatherium_text_jsonl",
            "source_schema": "pdf_text" if source.suffix.lower() == ".pdf" else "text",
            "source_path": str(source.resolve()),
            "source_sha256": source_hash.hexdigest(),
            "prepared_path": str(output.resolve()),
            "prepared_sha256": output_hash.hexdigest(),
            "total_records": valid,
            "valid_records": valid,
            "excluded_records": 0,
            "chunk_characters": TEXT_CHUNK_CHARS,
            "parser": "megatherium.dataset_import/1",
        }
        manifest_tmp = directory / f".{manifest_path.name}.{uuid4().hex}.tmp"
        with manifest_tmp.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(manifest_tmp, manifest_path)
        return manifest
    except Exception:
        temporary.unlink(missing_ok=True)
        if manifest_tmp:
            manifest_tmp.unlink(missing_ok=True)
        if output_created:
            output.unlink(missing_ok=True)
        raise


def inspect_dataset(path: str | Path, mapping: dict[str, str | None] | None = None) -> dict[str, Any]:
    """Dispatch supported local dataset formats to their streaming inspector."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".jsonl":
        return inspect_jsonl(source)
    if suffix == ".json":
        return inspect_json(source)
    if suffix in TABLE_EXTENSIONS:
        return inspect_table(source, mapping)
    if suffix in TEXT_EXTENSIONS | PDF_EXTENSIONS:
        return inspect_text(source)
    raise ValueError(f"Unsupported dataset file type: {suffix or '(no extension)'}")


def prepare_dataset(path: str | Path, output_dir: str | Path, mapping: dict[str, str | None] | None = None) -> dict[str, Any]:
    """Prepare supported JSONL and text-like files as canonical JSONL."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".jsonl":
        return prepare_jsonl(source, output_dir)
    if suffix == ".json":
        return prepare_json(source, output_dir)
    if suffix in TABLE_EXTENSIONS:
        if mapping is None:
            raise ValueError("Inspect the table and choose columns before preparation.")
        return prepare_table(source, output_dir, mapping)
    if suffix in TEXT_EXTENSIONS | PDF_EXTENSIONS:
        return prepare_text(source, output_dir)
    raise ValueError(f"Unsupported dataset file type: {suffix or '(no extension)'}")
