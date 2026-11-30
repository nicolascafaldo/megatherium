"""Isolated Hugging Face/PEFT LoRA worker, launched with a chosen Python environment."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any


def emit(event: str, **details: Any) -> None:
    print(json.dumps({"event": event, "time": time.time(), **details}, ensure_ascii=False), flush=True)


def load_config(path: str) -> dict[str, Any]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Training config must be a JSON object")
    for field in ("model", "dataset", "output_dir"):
        if not isinstance(config.get(field), str) or not config[field]:
            raise ValueError(f"Training config needs a {field} path")
    if not Path(config["model"]).is_dir():
        raise ValueError("Base model must be a local Hugging Face checkpoint folder with its tokenizer")
    if not Path(config["dataset"]).is_file():
        raise ValueError("Prepared dataset file does not exist")
    return config


def preflight(config: dict[str, Any]) -> tuple[Any, Any, Any, Any, Any, dict[str, Any]]:
    try:
        import datasets
        import peft
        import torch
        import transformers
        import trl
    except ImportError as error:
        raise RuntimeError(
            f"Training packages are missing from {sys.executable}: {error.name}. "
            "Install compatible PyTorch, Transformers, Datasets, PEFT, and TRL packages in this selected environment."
        ) from error

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        details = torch.cuda.get_device_properties(device)
        torch.empty((1,), device=device).fill_(1)
        torch.cuda.synchronize(device)
        accelerator = {
            "device": torch.cuda.get_device_name(device),
            "hip": getattr(torch.version, "hip", None),
            "architecture": getattr(details, "gcnArchName", None),
            "memory_bytes": int(getattr(details, "total_memory", 0)),
        }
        if not accelerator["hip"]:
            raise RuntimeError("PyTorch reports a CUDA device but not a HIP/ROCm build; this worker is configured for the local ROCm path.")
    else:
        if not config.get("allow_cpu", False):
            raise RuntimeError("No GPU is visible to this PyTorch environment. CPU training is disabled for this GPU LoRA run; verify ROCm device access or explicitly enable a future CPU profile.")
        accelerator = {"device": "CPU", "hip": None, "architecture": None, "memory_bytes": 0}
    if config.get("method") != "LoRA adapter":
        raise RuntimeError("This worker currently supports LoRA adapter training only. QLoRA and full fine-tuning are not connected.")
    return torch, datasets, peft, transformers, trl, accelerator


def load_causal_lm(transformers: Any, model_path: str, dtype: Any, model_config: Any | None = None) -> Any:
    load_options = {"torch_dtype": dtype, "local_files_only": True}
    if model_config is not None:
        load_options["config"] = model_config
    try:
        return transformers.AutoModelForCausalLM.from_pretrained(
            model_path,
            attn_implementation="sdpa",
            **load_options,
        )
    except ValueError as error:
        if "does not support an attention implementation through" not in str(error):
            raise
        emit("loading", message="SDPA is unsupported by a checkpoint component; retrying with eager attention")
        return transformers.AutoModelForCausalLM.from_pretrained(
            model_path,
            attn_implementation="eager",
            **load_options,
        )


def dataset_uses_multimodal_inputs(dataset_path: str) -> bool:
    modality_keys = {"image", "images", "image_url", "audio", "audio_url", "input_audio", "video", "video_url", "pixel_values", "audio_values"}
    modality_types = {"image", "image_url", "audio", "input_audio", "video"}

    def has_modality(value: Any) -> bool:
        if isinstance(value, dict):
            content_type = value.get("type")
            if isinstance(content_type, str) and content_type.lower() in modality_types:
                return True
            for key, item in value.items():
                if key.lower() in modality_keys and item not in (None, "", [], {}):
                    return True
                if has_modality(item):
                    return True
        elif isinstance(value, list):
            return any(has_modality(item) for item in value)
        elif isinstance(value, str):
            lowered = value.lower()
            return any(marker in lowered for marker in ("<image>", "<audio>", "<video>", "data:image/", "data:audio/"))
        return False

    with Path(dataset_path).open(encoding="utf-8") as dataset_file:
        for line in dataset_file:
            if line.strip() and has_modality(json.loads(line)):
                return True
    return False


def load_text_model_config(transformers: Any, model_path: str, dataset_path: str) -> tuple[Any, list[str]]:
    model_config = transformers.AutoConfig.from_pretrained(model_path, local_files_only=True)
    if dataset_uses_multimodal_inputs(dataset_path):
        return model_config, []
    omitted = []
    for attribute in ("vision_config", "audio_config"):
        if getattr(model_config, attribute, None) is not None:
            setattr(model_config, attribute, None)
            omitted.append(attribute.removesuffix("_config"))
    return model_config, omitted


def find_lora_target_modules(model: Any, linear_type: type) -> list[str]:
    preferred = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    targets: set[str] = set()
    for name, module in model.named_modules():
        if name.rsplit(".", 1)[-1] not in preferred:
            continue
        if isinstance(module, linear_type):
            targets.add(name)
            continue
        wrapped_linear = getattr(module, "linear", None)
        if isinstance(wrapped_linear, linear_type):
            targets.add(f"{name}.linear")
    return sorted(targets)


def train(config: dict[str, Any]) -> None:
    torch, datasets, peft, transformers, trl, accelerator = preflight(config)
    emit("preflight", status="passed", accelerator=accelerator,
         versions={"torch": torch.__version__, "transformers": transformers.__version__, "datasets": datasets.__version__, "peft": peft.__version__, "trl": trl.__version__})

    model_path = config["model"]
    dataset_path = config["dataset"]
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    device_is_hip = accelerator["hip"] is not None
    dtype = torch.float16 if device_is_hip else torch.float32

    emit("loading", message="Loading the selected local tokenizer and checkpoint")
    model_config, omitted_components = load_text_model_config(transformers, model_path, dataset_path)
    if omitted_components:
        emit("loading", message=f"Text-only dataset detected; omitting unused {' and '.join(omitted_components)} towers to preserve GPU memory")
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise RuntimeError("Tokenizer has neither a pad token nor an EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    model = load_causal_lm(transformers, model_path, dtype, model_config)
    model.config.use_cache = False
    if config.get("gradient_checkpointing"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    target_modules = config.get("target_modules")
    if not target_modules:
        target_modules = find_lora_target_modules(model, torch.nn.Linear)
        if not target_modules:
            raise RuntimeError("Could not find supported LoRA projection layers in this checkpoint. Choose another model architecture or import a recipe that specifies target modules.")
    lora = peft.LoraConfig(
        r=int(config["lora_rank"]),
        lora_alpha=int(config["lora_alpha"]),
        lora_dropout=float(config.get("lora_dropout", 0.05)),
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = peft.get_peft_model(model, lora)
    model.print_trainable_parameters()

    emit("loading", message="Loading the prepared local dataset")
    train_dataset = datasets.load_dataset("json", data_files=dataset_path, split="train")
    if not len(train_dataset):
        raise RuntimeError("Prepared dataset contains no training examples")

    config_type = trl.SFTConfig
    trainer_type = trl.SFTTrainer
    config_parameters = inspect.signature(config_type).parameters
    trainer_parameters = inspect.signature(trainer_type).parameters
    args: dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": int(config["micro_batch_size"]),
        "gradient_accumulation_steps": int(config.get("gradient_accumulation_steps", 1)),
        "learning_rate": float(config["learning_rate"]),
        "num_train_epochs": float(config["epochs"]),
        "fp16": device_is_hip,
        "bf16": False,
        "logging_steps": 1,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "optim": "adamw_torch",
        "gradient_checkpointing": bool(config.get("gradient_checkpointing", True)),
        "report_to": "none",
        "max_length" if "max_length" in config_parameters else "max_seq_length": int(config["sequence_length"]),
    }
    if "gradient_checkpointing_kwargs" in config_parameters:
        args["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    training_args = config_type(**args)
    trainer_args = {"model": model, "train_dataset": train_dataset, "args": training_args}
    processing_key = "processing_class" if "processing_class" in trainer_parameters else "tokenizer"
    trainer_args[processing_key] = tokenizer
    trainer = trainer_type(**trainer_args)
    emit("training", status="started", rows=len(train_dataset), output_dir=str(output_dir))
    result = trainer.train()
    emit("saving", message="Saving adapter and tokenizer")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    metrics = {key: value for key, value in result.metrics.items() if isinstance(value, (str, int, float, bool))}
    (output_dir / "megatherium-run.json").write_text(json.dumps({"config": config, "metrics": metrics}, indent=2), encoding="utf-8")
    emit("completed", output_dir=str(output_dir), metrics=metrics)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--preflight", action="store_true")
    arguments = parser.parse_args()
    try:
        config = load_config(arguments.config)
        if arguments.preflight:
            _torch, _datasets, _peft, _transformers, _trl, accelerator = preflight(config)
            emit("preflight", status="passed", accelerator=accelerator)
        else:
            train(config)
        return 0
    except Exception as error:
        emit("failed", error=str(error), traceback=traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
