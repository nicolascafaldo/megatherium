# Megatherium product and engineering plan

**Status:** GTK workflow implemented; local LoRA worker connected and smoke-tested on gfx900; further hardening and packaging remain  
**Date:** 2026-11-27  
**Purpose:** Agree on product behavior and a practical stack before expanding the GTK shell.

## 1. Product direction

Megatherium is a local-first desktop workbench for preparing, running, and managing small-model fine-tuning and quantization jobs on workstation hardware. It should make constrained hardware understandable: show what the machine can support, estimate memory before a job starts, and explain which parts of the software stack are limiting it.

The primary design goal is predictable, recoverable work on older systems. “Fast” should mean avoiding needless setup and memory waste, then using the best compatible backend available. Megatherium **will support gfx900 for a clearly named, reproducible reference configuration**. The promise attaches to that maintained configuration and tested workflows, not every distro, driver, model, or ROCm release.

### Initial user profiles

- **Older AMD workstation:** AMD GPU such as Vega/gfx900, finite VRAM, Linux ROCm/HIP environment that may require a carefully matched version or custom build.
- **CPU-heavy enterprise workstation:** multi-socket Xeon system, large DDR4 pool, possibly no usable accelerator. CPU training/inference remains a real fallback with explicit speed expectations.
- **Mixed machine:** GPU for some phases, host RAM/CPU for model loading, preprocessing, or partial layer placement.

The Lenovo P910 is an example platform, not a fixed hardware specification. The supplied machine details define our first profile; confirm the inventory matches the P910 intended for support.

### First reference machine (user-provided)

- Fedora Linux 45 x86_64, kernel `7.3.6-300.fc45.x86_64`, UEFI BIOS `S02KT73A (0.73)`, Sway 1.12 on Wayland.
- 2 × Intel Xeon E5-2660 v3, reported as 40 logical CPUs.
- 251.75 GiB host RAM, 8 GiB swap (currently no swap in use).
- AMD Radeon PRO WX 9100 discrete GPU; Vulkan reports Mesa RADV 26.2.7. AMD lists this card as Vega with 16 GB HBM2. Treat gfx900 as the expected target, then require runtime confirmation from `rocminfo` and the worker before marking it available.

This is the first machine to support, not just a generic gfx900 target. The exact OS/kernel plus GPU combination becomes a named compatibility profile.

## 2. Product principles

1. **Local by default.** Model files, datasets, logs, profiles, and checkpoints stay on the machine. Network features are opt-in and visible.
2. **Compatibility before configuration.** Probe hardware and software first; label combinations as supported, experimental, or unavailable, and link the reason to a tested profile.
3. **Honest resource estimates.** Estimate training memory by model, context, batch, optimizer, and adapter settings; show assumptions and a safety margin. Never turn an estimate into a guarantee.
4. **Useful fallbacks.** Offer CPU-only and inference/quantization paths where training acceleration is unavailable. Explain expected trade-offs.
5. **Recoverable jobs.** Save run configuration, logs, checkpoints, and exit status. Support resume only where the backend supports it.
6. **Keep the desktop light.** GTK/PyGObject owns the UI and orchestration. Large ML frameworks stay out of the GUI process.

## 3. Proposed application experience

### Main areas

- **Overview:** hardware summary, current jobs, available RAM/VRAM, recent models, and the next useful action.
- **Hardware & compatibility:** CPU sockets/cores, RAM, GPU/VRAM, kernel/OS, ROCm/HIP and framework versions, detected architecture, probe results, and support profile.
- **Models:** local model library, source format, size, architecture/tokenizer metadata, quantization, integrity, and disk location. No model download until the user requests it.
- **Ollama models:** connect to the user's local Ollama service, refresh its model list, and select any model Ollama reports as installed for chat, prompt testing, and inference benchmarking. The app must not re-download or copy those model blobs.
- **Inference playground:** choose an engine (Ollama, Megatherium's llama.cpp runner, or later supported runner), select a local model, stream output, and record latency/tokens/sec plus the execution device when available.
- **Datasets:** local JSONL/CSV selection, schema preview, sample counts, token length summary, and a small validation preview.
- **File-to-dataset prep:** accept local training data files through format-specific parsers, preview extracted content, and help the user convert documents or structured rows into raw-text, instruction/response, or conversation examples. Keep original files unchanged.
- **Recipe library/import:** create and save native Megatherium recipes, or import Unsloth notebooks/configs and recipes copied from other sources. Show a review screen with mapped, changed, and unsupported settings before saving or running.
- **Fine-tuning:** guided LoRA setup first; choose model, dataset, output, context length, micro-batch, gradient accumulation, epochs, learning rate, rank/alpha, checkpointing, precision, and placement.
- **Quantization:** convert supported model/adaptor formats and quantize GGUF output, with format/size/quality notes and output-space checks.
- **Jobs:** queue, logs, throughput, loss, memory use, checkpoint location, pause/stop where possible, and clear failure diagnostics.
- **Settings:** paths, backend environments, update policy, resource limits, and optional network/model-hub access.

### File and recipe workflows

**“Train on a file” means build a dataset from the user's content, then train on that dataset.** It does not mean every binary file can be passed directly to an LLM trainer. Add a parser interface so new file readers can be plugged in without changing the trainer. V1 should cover plain text/Markdown, source code, CSV/TSV, JSON/JSONL, and PDF text extraction. Treat OpenAI-style chat fine-tuning JSONL as a named, first-class JSONL schema: one JSON object per line with a `messages` array containing role/content records (including optional system messages). Parse and validate it locally, show line-level errors and sample previews, and normalize it into Megatherium's conversation dataset so it follows the same local training path. This format support does not require OpenAI credentials or upload data to OpenAI. Process large inputs in chunks/streams; show encoding errors, empty pages/rows, unsupported columns, token counts, and sample previews. Keep OCR and image/audio/video training as later optional pipelines with their own model and memory requirements.

Dataset preparation should produce one of a few explicit task shapes:

- **Raw text / continued pretraining:** a `text` sequence.
- **Instruction SFT:** `instruction`, optional `input`, and target `output`.
- **Conversation SFT:** ordered messages with roles and content, rendered using the selected model's chat template.

For OpenAI-style JSONL, validate supported roles and message structure, retain the original file unchanged, and preview how records map to the selected local model's chat template. Flag tool-call, image, audio, refusal, or other provider-specific payloads that the chosen local training path cannot represent; never silently flatten or discard them. Keep dataset-format import distinct from importing trainer settings or recipes. Support prompt/completion JSONL as a separately identified schema only after its mapping and acceptance examples are specified.

Never infer labels or assistant answers silently from an arbitrary document. Let the user select task type, column mapping, chunking, and template; validate and preview generated rows before training. Keep a manifest with source file path, size/hash, parser/version, transformations, exclusions, and resulting dataset hash so a run is reproducible.

### Recipe format and external imports

Create a versioned Megatherium recipe format with: recipe type (data preparation or training), base model/source revision, input files/dataset manifest, task format and column mapping, chat template, trainer/backend, precision, context, batch/accumulation, LoRA parameters, optimizer/scheduler, checkpoint policy, output path, resource limits, and source/provenance metadata.

Import paths to support:

- **Unsloth `.ipynb` and `.py` examples:** parse notebook JSON and Python syntax statically; extract recognized model, dataset, LoRA, precision, sequence length, and trainer settings. Support its data recipe transforms as a separate recipe type where they can map to our local parsers.
- **Other frameworks and tutorials:** import Megatherium JSON first, then selected TRL/Hugging Face settings, pasted text, and public recipe URLs when network access is explicitly enabled. OpenAI-style JSONL is handled by the dataset importer above, not interpreted as trainer configuration.
- **Unknown or framework-specific settings:** preserve the original source and expose unmapped fields; never silently drop a value or pretend an Unsloth-specific CUDA kernel setting works on ROCm/HIP.

Imported notebooks and scripts are **never executed as part of import**. Use static parsing of literal values, recognize supported syntax, and show a side-by-side conversion preview. Unsupported Python expressions stay as quoted source text for the user to interpret manually. Store source URL/file, revision or digest, import timestamp, and any attribution/license notes with the recipe. Web search results from ChatGPT are not a standardized recipe package; the practical v1 path is a pasted recipe or user-provided source URL with citations retained.

On run, validate the imported recipe against the selected model/backend/hardware and display a resource estimate plus a list of changed/unmapped fields. The user confirms the normalized recipe before launch.

### First-run path

1. Run a read-only system probe and show exactly what was discovered.
2. Detect Ollama at the local API address and list installed models without changing them.
3. Let the user choose or confirm an existing backend environment; do not modify drivers or system Python.
4. Run a small backend smoke test before advertising training capability.
5. Select an Ollama model for inference or a compatible source checkpoint for training.
6. Offer a conservative LoRA profile based on free memory, with the assumptions visible.
7. Run a short dry-run/preflight; only then enable **Start training**.

### Job state model

`Draft → Preflight → Queued → Starting → Running → Saving → Completed`

Terminal alternatives: `Cancelled`, `Failed`, `Interrupted`. Record state transitions and logs locally so closing the GUI does not erase job history. Initial MVP can support one active training job; concurrent jobs should wait until resource accounting works reliably.

## 4. Stack recommendation

| Layer | Recommendation | Reason |
|---|---|---|
| Desktop UI | Python 3 + GTK4 + PyGObject | Native Linux interface and small UI dependency footprint. Keep long-running work off the GTK main loop. |
| App core | Python standard library first; SQLite for job/model metadata if needed | Avoid a large service layer. Use a small, versioned internal API between UI and workers. |
| Job execution | Separate worker process per engine/environment; structured JSON Lines events on stdout, diagnostics on stderr | Keeps ML imports and crashes out of the UI, supports cancellation, logs, and environment isolation. |
| Training baseline | PyTorch + Hugging Face Transformers + PEFT LoRA, installed in a dedicated backend environment | Familiar adapter training path. PEFT reduces the number of trainable parameters and optimizer state compared with full fine-tuning. |
| Inference and GGUF quantization | `llama.cpp` tools (`llama-cli`/`llama-server`, `convert_hf_to_gguf.py`, `llama-quantize`) as optional external tools | Good CPU-first path and established GGUF conversion/quantization workflow. Build GPU variants only for a detected and validated target. |
| Ollama interop | Ollama's local HTTP API via Python stdlib; default `http://127.0.0.1:11434` | Lists user-pulled models and streams inference without duplicating Ollama's registry or adding a Python client dependency. |
| File parsers | Python standard library for text, CSV, JSON/JSONL, HTML; optional lightweight local parser for PDF | Add formats by capability; stream/chunk large documents and keep file parsing separate from training. |
| Recipe import | Versioned Megatherium JSON schema; static parsers for `.ipynb`, `.py`, JSON/YAML, and pasted/source text | Portable recipe conversion without executing external code. Keep framework-specific values visible when they cannot map. |
| Data | JSONL first; CSV import with explicit column mapping | Simple local format and low overhead. Keep dataset validation streaming so large files do not need to load wholly into RAM. |
| Packaging | Initially run from source/system GTK; later provide distro-aware package/Flatpak only after host ROCm access is solved | Bundling ROCm/driver stacks is brittle and potentially huge. The app should not silently install or replace them. |

### Backend boundaries

```text
GTK4 / PyGObject desktop
        │ local job definitions + JSONL events
        ├── training worker environment (PyTorch + Transformers + PEFT)
        ├── llama.cpp executable (CPU or validated HIP build)
        ├── Ollama local API (model catalog + chat/generate; likely Vulkan on gfx900 host)
        └── read-only system probe (OS, CPU, RAM, GPU, ROCm, framework smoke test)
```

The UI environment and training environment should be independently selectable. Do not import PyTorch in the GTK process. A backend manifest should record executable path, Python version, framework versions, ROCm/HIP versions, architecture targets, and the result of a known-good smoke test.

### Ollama integration contract

- Default to the loopback service `http://127.0.0.1:11434`; make the endpoint configurable. Do not start/install Ollama automatically. Do not enable network exposure by default.
- Use `GET /api/tags` to refresh Ollama's installed model catalog, `GET /api/ps` to inspect loaded models and VRAM residency, and `POST /api/chat` or `/api/generate` for streaming inference. Show the model digest, format, family, parameter size, and quantization level where the API reports them.
- Model pulls/deletes remain owned by Ollama in the first version. The user can pull through their existing Ollama workflow and press Refresh in Megatherium. Add app-initiated pulls only as an explicit opt-in later.
- Route inference requests to the exact Ollama model name/tag. Support whatever model formats/capabilities the connected Ollama instance can run; Megatherium should not impose a second model parser on the inference path.
- Keep v1 Ollama endpoints loopback-only. Supporting a remote/LAN endpoint would need a separate explicit opt-in and a clear prompt-data disclosure.
- Read Ollama model residency before training. Warn on VRAM contention and do not silently unload a model or interrupt an Ollama chat; offer an explicit user-controlled unload/close step.
- Keep training provenance separate from Ollama's runtime artifact. A pulled/quantized GGUF is usable for Ollama inference but is not automatically a valid Transformers training checkpoint. LoRA training requires an identified, compatible source checkpoint and tokenizer. Where a trained adapter is to be loaded back into Ollama, verify exact base-model identity and Ollama adapter support for that architecture before creating a derived Ollama model.

### Ollama on the gfx900 reference machine

Ollama's current ROCm GPU list does not include the Radeon PRO WX 9100/gfx900. Its docs describe Vulkan as an additional AMD GPU path, and Vulkan is already present on the host as Mesa RADV. Therefore, test Ollama inference using its Vulkan backend on this machine and verify actual GPU residency/performance; do not label the Ollama path HIP. The separate Megatherium `llama.cpp` HIP build and the PyTorch HIP training worker remain the routes for the confirmed HIP support promise. If Ollama falls back to CPU on this Vulkan stack, Ollama integration still works for inference but must show CPU execution and resource expectations honestly.

### Candidate gfx900 training canary: user's supplied script

Use the inline script as the starting specification for the first end-to-end training canary:

- **Model:** `Qwen/Qwen3-1.7B`, Hugging Face safetensors; load/compute in FP16 on gfx900, with BF16 disabled.
- **Dataset:** `petrpan26/typescript-code`, training split capped at 2,000 rows for the initial run. Keep the script's normalizer for `messages`, `instruction`/`output`, `code`, and `text`, but inspect real columns and preview formatted samples before training. Pin the Hub revisions and cache exact snapshots so the support run can be repeated offline.
- **Multiprocessing fix:** make the formatter accept `tokenizer` as an explicit argument and pass it with `Dataset.map(..., fn_kwargs={"tokenizer": tokenizer})`; do not depend on a mutable module global with `dataset_num_proc=4`. Python 3.14+ defaults to `forkserver` on POSIX, and Datasets requires a picklable map function for multiprocessing.
- **Adapter:** LoRA rank 16, alpha 32, dropout 0.05; target the listed Qwen projection and MLP modules.
- **Memory/speed profile:** sequence length 1,024, micro-batch 1, gradient accumulation 8, gradient checkpointing with non-reentrant mode, cache disabled, one epoch, and `adamw_torch`. Do not add bitsandbytes to the reference text-training environment.
- **Attention:** test PyTorch SDPA on HIP. Keep eager attention as a correctness fallback; do not require FlashAttention on gfx900.
- **Output:** adapter and tokenizer written to a fresh local output directory; retain checkpoints/logs and record peak GPU/host memory, step time, token throughput, loss, and exact software/model/data revisions.

Treat this as a candidate until it completes on the real WX 9100. A 1.7B model's FP16 weight file is only one part of training memory; activations, temporary buffers, optimizer state, and fragmentation still require measurement. The script's “under 12 GB” headroom is a hypothesis to test, not an app promise. For a deterministic single-GPU run, compare `device_map="auto"` against an explicit single-device placement; record whichever passes the preflight and training canary. Pin a Transformers version that includes Qwen3 and a matching TRL version because the user script uses the current `SFTConfig`/`processing_class` API.

## 5. Legacy hardware and compatibility strategy

### gfx900 is a v1 requirement, with a maintained reference stack

AMD’s current ROCm 10.2 framework matrix does not list gfx900 among its current framework targets. However, AMD’s ROCm/TheRock project lists an architecture-specific `device-gfx900` package for the MI25 and marks gfx900 as build passing; it is not yet marked sanity tested or release ready in the project’s GPU status table. That gives us a credible engineering route, but not a ready-made support claim. We need to turn that route into our own reproducible and tested backend profile.

**Reference route, in order:**

1. **Candidate:** evaluate TheRock’s gfx900-specific PyTorch/ROCm package set. Pin the exact torch, device wheel, runtime, Python and dependencies by version and hash; avoid unrelated packages such as torchvision for text-only LLM training.
2. **Known-good environment:** package that exact worker stack as a separate, reproducible backend environment. Keep GTK/PyGObject in the system/UI environment. Never upgrade this training profile in place; introduce a new profile version and rerun hardware checks.
3. **Fallback if the candidate fails:** build a targeted PyTorch worker from the ROCm/PyTorch sources with `PYTORCH_ROCM_ARCH=gfx900`, using compatible TheRock/ROCm components. Disable or replace kernels that are not implemented for gfx900. Publish and pin the resulting worker artifact and its build recipe. AMD’s own installation guidance describes targeted source builds when a prebuilt package lacks the GPU code object.
4. **Inference and quantization:** separately build `llama.cpp` with HIP enabled and the explicit `gfx900` target. This path can support GGUF inference and quantization without coupling those tasks to the PyTorch training stack.
5. **Regression ownership:** keep a physical gfx900 machine available for the project’s end-to-end training and inference canary. A compile-only CI job does not qualify as support.

This turns “gfx900 supported” into a product commitment: Megatherium maintains and tests a gfx900 worker profile even if the general-purpose upstream ROCm profile moves on. We can promise performance within a measured envelope after benchmarking; we should not promise that gfx900 matches modern accelerators.

The confirmed v1 gfx900 support contract is **GPU LoRA training plus HIP inference**. It should name exact Fedora/kernel, Python/backend profile, PyTorch/ROCm build, GPU/VRAM, and tested model families. Other combinations should be reported as unvalidated until they pass the same canary. QLoRA and full fine-tuning remain out of the v1 promise until they pass their own training and memory tests. Keep the UI on system PyGObject and isolate the ML worker in a separately pinned environment; do not mutate a user's existing Python environment.

### Fedora 45 host strategy

Fedora 45 is a first-class host target even though the current ROCm supported-OS list does not include Fedora and TheRock's build guide still marks Fedora as needing contribution/work. Keep GTK/PyGObject native on Fedora. First evaluate a pinned OCI worker image based on a ROCm documented Linux userspace (start with Ubuntu 24.04) and pass only the AMD compute/render device nodes and the user's selected model, data, and output directories. Containers share the host kernel, so this does not remove the need for a working Fedora `amdgpu`/KFD driver or correct `/dev/kfd` and render-node permissions; it isolates ROCm/PyTorch user-space libraries and Python dependencies.

Use rootless Podman as the first candidate, then explicitly validate device access, group permissions, and Fedora SELinux behavior. If GPU access cannot be made reliable without broad host changes, provide a documented native worker environment or an opt-in system-managed Podman configuration; never silently disable SELinux or install kernel/ROCm drivers from the GUI. Keep the HIP build and PyTorch worker as separate profiles so a failure in one does not hide the other. AMD documents container launches with `/dev/kfd` and `/dev/dri` passed through, but that alone does not prove this Fedora host setup.

### Compatibility tiers

- **Validated:** exact OS/kernel, GPU target, runtime, framework, Python and end-to-end GPU training canary have passed on gfx900 hardware.
- **Experimental:** gfx900 is visible and the worker starts, but a complete training/inference canary has not passed. Do not label the workflow supported.
- **CPU fallback:** no validated GPU path; CPU worker is available if its requirements fit. Show a speed warning.
- **Unavailable:** required engine or hardware/runtime is absent. Explain the missing piece and point to read-only setup instructions.

Do not use `HSA_OVERRIDE_GFX_VERSION` as the basis of the gfx900 promise. Prefer the explicit target build and per-device package route. Treat custom builds as first-class, pinned project artifacts with published provenance; never hide them behind a fake device identity or execute elevated driver commands from the application.

### Memory policy

- Probe total and currently available host RAM, GPU VRAM when available, swap, and model file size.
- Reserve headroom for OS, desktop, dataloader, and checkpoint writes.
- For training estimates, include model weights, gradients/trainable adapter, optimizer state, activations/context, temporary buffers, and checkpointing behavior. Clearly mark unknown terms.
- Default to LoRA, micro-batch 1, gradient accumulation, modest sequence length, gradient checkpointing, and conservative worker counts. Make each default editable.
- Do not promise full fine-tuning or QLoRA on AMD until the selected stack and quantized kernels pass a real preflight on that target.
- Add an optional “protect the workstation” memory limit and stop/pause policy after the first working backend exists.
- On the reference machine, 251.75 GiB host RAM does not remove the WX 9100's 16 GiB VRAM limit. Begin with small open models and measure context/batch effects; do not turn system RAM into a GPU-fit claim. With 8 GiB swap, warn against using swap as training memory.
- Benchmark data loading and CPU affinity on one Xeon socket versus both sockets. Let the user set a CPU thread budget; do not occupy all reported logical CPUs by default on a shared workstation.

## 6. Milestones

### Phase 0 — Prove the gfx900 reference worker

- Use Fedora 45 / kernel 7.3.6 and the WX 9100 as the named target; confirm the GPU's reported gfx target, VRAM, host driver, KFD/render device nodes, and PCI identity at runtime.
- Prove a pinned rootless Podman worker can use the GPU with Fedora SELinux enforcing and least-privilege device/data mounts. Start from an Ubuntu 24.04 userspace image. Fall back to an explicitly documented native worker if this fails.
- Identify the actual Fedora package/runtime versions, disk space, storage filesystem, device permissions, and Sway/Wayland behavior needed by the GTK app.
- Turn the user's inline Qwen3 + TRL script into a version-pinned canary file, preserving the profile above and adding deterministic model/dataset revisions, schema preview, adapter-change check, and telemetry capture.
- Test TheRock gfx900 wheels first. If those fail the canary, build a targeted PyTorch profile with `PYTORCH_ROCM_ARCH=gfx900` and pin it.
- Build a `llama.cpp` HIP binary for gfx900 and validate a small GGUF inference/benchmark.
- Run an end-to-end adapter training canary: forward, backward, optimizer step, checkpoint write, reload, and confirm weights changed on the AMD GPU.
- Record resource use, tokens/sec or steps/sec, and the supported model/context envelope.

**Exit:** one maintained **Fedora 45 + kernel 7.3.6 + WX 9100/gfx900** profile passes GPU LoRA training and GGUF HIP inference on the physical workstation. Verify memory use and benchmark a tiny model, then one practical model selected for v1. This is the minimum evidence required for the support promise.

### Phase 1 — Local workbench foundation

- Replace profile-only shell behavior with application services and typed job/profile models.
- Implement hardware/software inventory, local model and dataset discovery, backend selection, settings, and structured logs.
- Build a process supervisor with cancellation, crash handling, resource sampling, and JSONL event protocol.
- Add UI states for validated/experimental/CPU/unavailable.

**Exit:** app can probe the target machine, show accurate local inventory, and manage a mock worker without freezing the UI.

### Phase 2 — Inference and quantization

- **Done (API discovery):** started the installed Ollama daemon temporarily on an alternate loopback port and verified the client queried `/api/tags` and `/api/ps`; no models were installed in this Ollama store, so live prompt generation remains unverified.
- On Fedora/WX 9100, test Ollama's Vulkan/RADV path separately from the HIP support gate; report actual GPU/CPU placement instead of assuming the backend.
- **Done (quantization canary):** built and installed official llama.cpp v1.1.0 CPU quantizer/converter under the Megatherium user-data tools path, without changing system packages or the training venv.
- Add GGUF model inspection and CPU inference first, then HIP inference only for validated profiles.
- **Done (first execution path):** cancellable conversion/quantization workers, disk-space preflight, no-overwrite output handling, streamed logs, and temporary F16 cleanup.
- **Canary passed:** local Qwen3-0.6B Hugging Face checkpoint converted to F16 GGUF and quantized to Q4_K_M; output was 484,220,288 bytes. The GTK Quantization page also quantized a temporary GGUF through the UI.

**Exit:** user can quantize one supported local model and run a small inference prompt end-to-end. Ollama API behavior is unit-tested; the local Ollama daemon was not running for an end-to-end inference check.

### Phase 3 — Fine-tuning MVP

- **Done (first canary):** separate worker process using a selected Python environment, Transformers + PEFT + TRL LoRA, local checkpoint/tokenizer, prepared JSONL, HIP preflight, streamed status, stop control, and adapter/metrics output.
- Validate dataset schema and produce a transparent memory estimate.
- **Canary passed:** one synthetic example and one epoch on the local Qwen3-0.6B cache, AMD Radeon PRO WX 9100 (`gfx900:xnack-`), HIP 7.2.53211, Torch 2.12.0, Transformers 5.24.1, Datasets 5.2.0, PEFT 0.22.0, and TRL 1.19.0; adapter output was written under `/tmp`.
- Still add a transparent memory estimate, peak VRAM/RAM telemetry, resume/interrupt recovery, run history, adapter validation, and model-specific target-module review.
- Keep CPU training disabled until it has an explicit profile and realistic speed guidance. Expand GPU support only after measured runs.

**Exit:** repeatable user-selected fine-tune with saved adapter, logs, and a known resource envelope across the maintained compatibility profile.

### Phase 4 — Expand gfx900 coverage and workstation polish

- Retain the proven gfx900 worker as a pinned support channel; upgrade only by testing a candidate channel beside it.
- Test selected gfx900/ROCm combinations independently; publish the supported reference profile and its install/build guidance.
- Add CPU affinity/NUMA guidance for dual-socket systems after measuring benefits.
- Benchmark memory/speed defaults across target profiles; add multi-GPU only if a real use case is confirmed.
- Package for target Linux distributions without bundling or mutating the host driver stack.

**Exit:** published matrix of tested configurations, limitations, and reproducible setup steps.

## 7. Risks and decisions to keep visible

- **Legacy AMD stack drift:** upstream ROCm and framework support may drop old targets or Python versions. Maintain our own pinned gfx900 worker build and preserve the last known-good artifact instead of following latest blindly.
- **Python/runtime mismatch:** AMD's supported Python range depends on the selected ROCm and framework build. Keep the GUI and ML worker environments separate and pin their versions together.
- **Quantization ≠ training:** llama.cpp’s `llama-quantize` is a GGUF artifact tool; it is not the main LoRA training stack.
- **False performance expectations:** dual Xeons and DDR4 capacity do not guarantee fast fine-tuning. CPU generation, memory bandwidth, NUMA topology, GPU VRAM, and model/context size dominate.
- **Platform assumptions:** Lenovo P910 configurations vary; do not bake a specific CPU/RAM/GPU configuration into detection or defaults.
- **Environment management:** never modify system ROCm, kernel modules, or the user’s existing venv automatically. Offer instructions and let the user choose an isolated environment.
- **Data safety:** never overwrite source weights; require an explicit output directory and enough free disk for temporary and final files.

## 8. Initial acceptance criteria for v1

- App starts without importing PyTorch or Transformers in the GUI process.
- Hardware probe is read-only, bounded in time, and reports unknown rather than guessing.
- User can select a backend environment and see its exact Python/framework/runtime/target details.
- A run cannot start before preflight verifies model, dataset, output path, backend smoke test, and memory estimate.
- Jobs write recoverable config/log/status records locally and can be stopped without closing the UI.
- CPU fallback remains available when GPU support is absent, with clear speed guidance.
- Quantization output is a new file and includes the command/tool version used.
- gfx900 is a first-class supported target with one named reference stack; the UI shows whether the selected environment matches it and explains deviations.
- The Fedora 45/WX 9100 reference profile passes the end-to-end canary with Fedora SELinux enforcing; users can inspect the exact worker image digest and library versions.
- Megatherium discovers and uses every model listed by the connected Ollama instance through the API, without copying model blobs; it reports whether the Ollama request used GPU or CPU where that runtime exposes the information.
- Users can build a validated training dataset from supported local files and inspect samples/mappings before training; source files are not modified.
- Users can import OpenAI-style chat JSONL locally, inspect validation errors and normalized conversation samples, then train through the same dataset path; unsupported provider-specific payloads are surfaced before launch.
- Users can import an Unsloth notebook/script or a supported declarative recipe, see its provenance and all unmapped settings, then save a reviewed Megatherium recipe without executing imported code.

### Implemented first slice

- Added a dependency-free streaming reader for common JSONL training schemas with supported chat roles, assistant-target validation, capped line-level diagnostics, and up to three previews.
- Added a local JSONL inspection flow to the Training page. Invalid and provider-specific fields are shown as issues; preparation revalidates the file and streams valid examples into a canonical local JSONL copy.
- Preparation writes a SHA-256 provenance manifest with source/output hashes and excluded-record counts. The saved profile points to the prepared dataset and manifest, never the unfiltered source file.
- Extended JSONL detection to instruction/input/output, prompt/completion, and plain text/code rows. Chat-like records normalize to `messages`; text/code stays in the `text` field. Mixed schemas are reported and excluded from the canonical dataset.
- Added local `.txt`, Markdown, and common source-code/text configuration imports. They are streamed into bounded 4,096-character text rows; empty files are rejected and source files remain unchanged.
- Added CSV/TSV header inspection and explicit mappings for text, prompt/completion, and instruction/input/output columns. The chosen mapping is recorded in the prepared dataset manifest and training profile.
- Added JSON object/array imports using the common row schemas, with a 32 MiB cap to bound whole-document parser memory; JSONL remains the path for larger datasets.
- Added optional PDF extraction through the system `pdftotext` command, streaming output into bounded chunks with a 120-second limit. Scanned-image PDFs still require a later OCR pipeline.
- Added a loopback-only Ollama client for automatic installed-model sync, loaded-model/VRAM reporting, and streamed one-shot local chat. The Models page lists all API-reported models and lets the user prompt any installed entry without pulling or copying model blobs.
- Added auto-synced Ollama entries to the Training base-model selector. Selecting one warns that it is an inference artifact and LoRA needs a compatible source checkpoint; saved drafts retain the Ollama source marker.
- Added declarative JSON plus static `.py`/`.ipynb` recipe import. Supported settings are reviewable and saveable as local versioned JSON; dynamic values, conflicts, and unknown setting names are listed, and source code is never executed.
- Added an explicit “Apply compatible settings” action. It bounds values to current form ranges, requires exact local model-file matches and existing dataset paths, and reports skipped settings for manual review.
- Dataset inspection is a preparatory UI feature only. The profile remains marked as backend-not-connected; no training job is launched.

## 9. Questions to settle with the user

1. **Confirmed:** Fedora 45 x86_64 / kernel 7.3.6, dual Xeon E5-2660 v3, WX 9100, 251.75 GiB RAM, and 8 GiB swap define the first reference machine.
2. Please confirm these details describe the Lenovo P910 we intend to support, and share its storage layout/free space when convenient.
3. **Confirmed:** v1 promises GPU LoRA training plus HIP inference on gfx900; QLoRA and full fine-tuning are gated on later validation.
4. The supplied canary downloads a public model and dataset from Hugging Face. Should the app allow opt-in Hub downloads for setup, then cache and run locally, or should users provide those files separately?
5. **Confirmed:** prioritize local training data files, including OpenAI-style chat JSONL. Model-weight files still need to be compatible base checkpoints for the selected architecture and training backend.

## 10. Technical references

- [AMD ROCm 10.2 compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html) — stack alignment, framework versions, Python versions, and supported target matrix.
- [AMD Radeon PRO WX 9100 specifications](https://www.amd.com/en/support/downloads/drivers.html/graphics/radeon-pro/radeon-pro-wx-x100-series/radeon-pro-wx-9100.html) — Vega architecture, 16 GB HBM2, and board details.
- [AMD ROCm 7.14.1 changelog](https://rocm.docs.amd.com/en/docs-7.14.1/release/changelog.html) — gfx900/gfx803 are not built by default by affected components; explicit CMake target selection may be required.
- [ROCm/TheRock release and device-package notes](https://github.com/ROCm/TheRock/blob/main/RELEASES.md) — lists the `device-gfx900` package target for AMD Instinct MI25.
- [ROCm/TheRock GPU status](https://github.com/ROCm/TheRock/blob/main/SUPPORTED_GPUS.md) — gfx900 currently builds in TheRock but is not marked sanity-tested/release-ready; this is why Megatherium needs its own hardware canary.
- [ROCm PyTorch source build guidance](https://github.com/ROCm/rocm-install-on-linux/blob/develop/docs/install/3rd-party/pytorch-install.rst) — set `PYTORCH_ROCM_ARCH` to explicitly build for a target when prebuilt code objects are missing.
- [TheRock environment setup guide](https://github.com/ROCm/TheRock/blob/main/docs/environment_setup_guide.md) — identifies Fedora as a configuration still needing contribution/work and documents build environment constraints.
- [AMD ROCm container installation guidance](https://rocm.docs.amd.com/en/latest/how-to/docker.html) — container device pass-through requirements for `/dev/kfd` and `/dev/dri`.
- [AMD ROCm release notes: AI ecosystem support](https://rocm.docs.amd.com/en/latest/about/release-notes.html) — PyTorch framework/Python version support and GPU target constraints.
- [llama.cpp HIP build instructions](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) — HIP build and explicit GPU target selection.
- [llama.cpp quantization guide](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) — conversion plus quantization workflow, output formats, and memory buffer cap.
- [Poppler `pdftotext` manual](https://manpages.debian.org/testing/poppler-utils/pdftotext.1.en.html) — the utility can send extracted text to stdout for streaming; PDF support remains an optional system tool.
- [Hugging Face PEFT integration](https://huggingface.co/docs/transformers/peft) — adapter fine-tuning behavior and supported methods.
- [Qwen3-1.7B model card](https://huggingface.co/Qwen/Qwen3-1.7B) and [Transformers Qwen3 model docs](https://huggingface.co/docs/transformers/model_doc/qwen3) — model artifacts and architecture integration.
- [Transformers attention backends](https://huggingface.co/docs/transformers/en/attention_interface) — SDPA and eager backend behavior.
- [TRL SFTTrainer docs](https://huggingface.co/docs/trl/main/sft_trainer) — `SFTConfig`, text field, sequence length, and dataset preprocessing controls used by the canary.
- [Python 3.15 multiprocessing docs](https://docs.python.org/3.15/library/multiprocessing.html) and [Datasets `map` reference](https://huggingface.co/docs/datasets/package_reference/main_classes) — process start behavior and the picklability/`fn_kwargs` requirements for parallel dataset mapping.
- [Unsloth fine-tuning guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide), [dataset guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/datasets-guide), and [notebook catalog](https://unsloth.ai/docs/get-started/unsloth-notebooks) — model/training settings, task-shaped data formats, and notebook sources that recipe import should accommodate.
- [OpenAI supervised fine-tuning guide](https://developers.openai.com/api/docs/guides/supervised-fine-tuning) and [fine-tuning data format guidance](https://help.openai.com/en/articles/6811186-how-do-i-format-my-fine-tuning-data-for-the-openai-api) — reference for chat-style JSONL structure; Megatherium's importer uses compatible local data without calling the OpenAI API.
- [ChatGPT web search documentation](https://help.openai.com/en/articles/9237897-searching-the-web-with-chatgpt) — web-search answers can include source citations/links; they are not a standard recipe-file format.
- [Ollama API: list models](https://docs.ollama.com/api/tags), [running models](https://docs.ollama.com/api/ps), [chat](https://docs.ollama.com/api/chat), and [generate](https://docs.ollama.com/api/generate) — model discovery, residency, and inference endpoints.
- [Ollama hardware support](https://github.com/ollama/ollama/blob/main/docs/gpu.mdx) — ROCm GPU list and Vulkan as an additional GPU backend.
- [Ollama import adapters](https://github.com/ollama/ollama/blob/main/docs/import.mdx) — model/adapter import and architecture/base matching requirements.
