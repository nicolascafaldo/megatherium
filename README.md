# Megatherium

Megatherium is a native GTK4/PyGObject desktop shell for local model training and quantization workflows, with a focus on memory-constrained and older workstation hardware.

## Run

Run with a Python installation that has PyGObject and GTK4 available:

```sh
python megatherium.py
```

Install GTK4 and PyGObject from your Linux distribution's packages if they are not already available.
The Training page's starter checkpoint installer uses Python's standard library and needs no additional Python package. It downloads the selected public checkpoint and its tokenizer into Megatherium's model folder only after the user clicks Install.
PDF text extraction additionally requires the optional `pdftotext` command (Poppler). Scanned PDFs need OCR and are not supported by this import path.

For LoRA training, select the Python executable from a dedicated environment that already contains compatible PyTorch/HIP, Transformers, Datasets, PEFT, and TRL packages. The GUI stays in its lightweight GTK environment; training runs in a separate process. The worker requires a local Hugging Face checkpoint (including its tokenizer) and a ROCm-visible GPU. Ollama models remain inference-only. Start with a small dataset and short sequence length; the worker preflights HIP before loading the model.

The Quantization page runs the local CPU `llama.cpp` converter and quantizer. On this workstation, llama.cpp v1.1.0 is installed under `~/.local/share/megatherium/tools/llama.cpp`; set `MEGATHERIUM_LLAMA_CPP_DIR` to use another installation. GGUF files can be quantized directly. Local Hugging Face checkpoints are first converted to F16 GGUF using the selected training Python (which needs Transformers), then quantized; the temporary F16 file is removed afterward. The app checks available output space and does not overwrite an existing output.

## Current scope

- Native GTK4 interface with Overview, Models, Training, Quantization, and System pages.
- Local model file discovery for GGUF, safetensors, and common PyTorch weight extensions.
- Search public Hugging Face text-generation models by name, filter results to repositories that include configuration, supported weight files, and a tokenizer, then download the selected repository as one local checkpoint. Users can also enter a repository ID directly; no model family is built into the app. Search and downloads use Python's standard library; downloads use a hidden staging folder, can resume interrupted files, and appear as local checkpoints after validation.
- Optional Ollama integration through loopback only: automatically sync installed and loaded models on startup, on entering Models, and periodically while open; show Ollama-reported VRAM residency; offer installed Ollama entries in the Training base-model selector with an inference-only compatibility warning; and send local prompts with streamed output. Megatherium never pulls, copies, or deletes Ollama model files.
- Local JSON profile saving for fine-tuning and quantization settings, including LoRA rank/alpha and learning rate; separate workers run LoRA training and GGUF quantization, stream logs/status, and save adapters or quantized models without blocking GTK.
- Static JSON/Python/Jupyter recipe import extracts literal model, dataset, LoRA, and training settings for review; compatible existing local values can be applied to the form, and imported code is never executed.
- Local validation, preview, and preparation for chat, instruction/input/output, prompt/completion, and text/code JSONL; JSON documents up to 32 MiB; CSV/TSV with explicit column mapping; plain text, Markdown, and common source files; and optional PDF text extraction through Poppler. Text is streamed into 4,096-character chunks. Outputs canonical JSONL and a SHA-256 provenance manifest before saving a training profile.
- Optional local CPU, memory, and ROCm agent probe using system files and `rocminfo`.
- No hosted inference dependency; network calls happen only for explicit Hugging Face model search/downloads or connection to the configured local Ollama endpoint. Dataset preparation, training, and quantization operate on local files.

## Testing

gfx900 - LoRA path has completed both a worker-level and GUI-launched one-example smoke run on the Radeon PRO WX 9100 using ROCm/HIP 7.2, Transformers 5.24.1, PEFT 0.22.0, and TRL 1.19.0. GGUF quantization and Hugging Face-to-Q4_K_M conversion have also completed on a local 0.6B checkpoint. These are reference canaries, not broad compatibility claims for other driver, kernel, Python, model, or ROCm combinations.

## Checks

Run the dependency-free test suite and syntax checks with:

```sh
ruff check *.py tests
python3 -m unittest discover -s tests -v
python3 -m compileall -q megatherium.py dataset_import.py recipe_import.py ollama_client.py checkpoint_download.py model_catalog.py training_worker.py quantization_worker.py tests
git diff --check
```
