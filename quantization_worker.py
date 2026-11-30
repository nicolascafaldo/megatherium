"""Run local Hugging Face-to-GGUF conversion and llama.cpp quantization."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
import traceback
from pathlib import Path
from typing import Any

QUANT_TYPES = {"Q4_K_M", "Q4_0", "Q5_K_M", "Q8_0", "IQ3_M"}
CURRENT_PROCESS: subprocess.Popen[str] | None = None


def emit(event: str, **details: Any) -> None:
    print(json.dumps({"event": event, "time": time.time(), **details}, ensure_ascii=False), flush=True)


def load_config(path: str) -> dict[str, Any]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Quantization config must be a JSON object")
    for field in ("source", "output", "quant_type", "tool_dir", "python"):
        if not isinstance(config.get(field), str) or not config[field]:
            raise ValueError(f"Quantization config needs a {field} value")
    if config["quant_type"] not in QUANT_TYPES:
        raise ValueError(f"Unsupported quantization type: {config['quant_type']}")
    source = Path(config["source"])
    if not source.exists() or (not source.is_file() and not source.is_dir()):
        raise ValueError("Selected model path does not exist")
    if source.is_file() and source.suffix.lower() != ".gguf":
        raise ValueError("Select a GGUF file or a local Hugging Face checkpoint folder")
    if Path(config["output"]).suffix.lower() != ".gguf":
        raise ValueError("Quantization output must use the .gguf extension")
    if Path(config["output"]).exists():
        raise FileExistsError("Output already exists; choose a new output filename")
    tool_dir = Path(config["tool_dir"])
    if not (tool_dir / "bin" / "llama-quantize").is_file():
        raise FileNotFoundError(f"llama-quantize was not found in {tool_dir / 'bin'}")
    if source.is_dir() and not (tool_dir / "convert_hf_to_gguf.py").is_file():
        raise FileNotFoundError(f"Hugging Face converter was not found in {tool_dir}")
    if not Path(config["python"]).is_file():
        raise FileNotFoundError("Selected Python environment no longer exists")
    return config


def _run(command: list[str], env: dict[str, str], description: str) -> None:
    global CURRENT_PROCESS
    emit("command", message=description)
    CURRENT_PROCESS = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    assert CURRENT_PROCESS.stdout is not None
    try:
        for line in CURRENT_PROCESS.stdout:
            stripped = line.rstrip()
            if stripped:
                emit("log", message=stripped)
        return_code = CURRENT_PROCESS.wait()
    except BaseException:
        if CURRENT_PROCESS.poll() is None:
            CURRENT_PROCESS.terminate()
            try:
                CURRENT_PROCESS.wait(timeout=5)
            except subprocess.TimeoutExpired:
                CURRENT_PROCESS.kill()
                CURRENT_PROCESS.wait()
        raise
    finally:
        CURRENT_PROCESS = None
    if return_code:
        raise RuntimeError(f"{description} exited with status {return_code}")


def run(config: dict[str, Any]) -> None:
    source = Path(config["source"])
    output = Path(config["output"])
    tool_dir = Path(config["tool_dir"])
    quantizer = tool_dir / "bin" / "llama-quantize"
    threads = max(1, min(int(config.get("threads", 8)), os.cpu_count() or 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    source_bytes = sum(path.stat().st_size for path in source.rglob("*") if path.is_file()) if source.is_dir() else source.stat().st_size
    disk = os.statvfs(output.parent)
    free_bytes = disk.f_bavail * disk.f_frsize
    required = int(source_bytes * (2.5 if source.is_dir() else 1.1))
    if free_bytes < required:
        raise RuntimeError(f"Not enough free space beside the output. Estimated need: {required / (1024**3):.1f} GiB; available: {free_bytes / (1024**3):.1f} GiB")
    emit("preflight", status="passed", source=str(source), output=str(output), quant_type=config["quant_type"], threads=threads,
         source_bytes=source_bytes, available_bytes=free_bytes, estimated_temporary_bytes=required)

    env = os.environ.copy()
    runtime_dirs = [str(tool_dir / "bin"), str(tool_dir / "converter-deps" / "sentencepiece.libs")]
    if env.get("LD_LIBRARY_PATH"):
        runtime_dirs.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(runtime_dirs)
    converter_pythonpath = [str(tool_dir / "converter-deps"), str(tool_dir / "gguf-py")]
    if env.get("PYTHONPATH"):
        converter_pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(converter_pythonpath)
    intermediate = output.with_name(output.stem + ".f16.gguf")
    completed = False
    try:
        if source.is_dir():
            converter = tool_dir / "convert_hf_to_gguf.py"
            _run([config["python"], str(converter), str(source), "--outfile", str(intermediate), "--outtype", "f16"], env,
                 "Converting the selected Hugging Face checkpoint to F16 GGUF")
            quant_input = intermediate
        else:
            quant_input = source
        _run([str(quantizer), str(quant_input), str(output), config["quant_type"], str(threads)], env,
             f"Quantizing to {config['quant_type']}")
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError("Quantizer reported success but the output file is missing or empty")
        completed = True
        emit("completed", output=str(output), output_bytes=output.stat().st_size)
    finally:
        if not completed:
            output.unlink(missing_ok=True)
        if intermediate.exists() and config.get("keep_intermediate") is not True:
            intermediate.unlink(missing_ok=True)


def _terminate(_signum: int, _frame: Any) -> None:
    raise KeyboardInterrupt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    arguments = parser.parse_args()
    signal.signal(signal.SIGTERM, _terminate)
    try:
        config = load_config(arguments.config)
        run(config)
        return 0
    except KeyboardInterrupt:
        emit("cancelled", message="Quantization was cancelled")
        return 130
    except Exception as error:
        emit("failed", error=str(error), traceback=traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
