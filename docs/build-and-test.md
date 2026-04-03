# Build And Test

## Requirements

- CMake 3.16 or newer
- A C11/C++17 toolchain
- `ggml/` available in the repo root or pointed to with `-DQWEN3_SPEECH_GGML_DIR=...`

For Python-side tooling such as conversion or validation scripts, use `uv run` or `uvx`. Do not use `pip` or bare `python` in project workflows.

Vulkan-specific builds raise the floor slightly:

- CMake 3.19 or newer
- a Vulkan SDK or development package that provides the loader and CMake package files
- `glslc`, because ggml's Vulkan backend compiles shader assets at build time
- a Vulkan runtime/driver on the target machine if you want the Vulkan backend to register at runtime

## Common Build

```bash
cmake -S . -B build \
  -DQWEN3_SPEECH_BUILD_TESTS=ON \
  -DQWEN3_SPEECH_BUILD_CLI=ON

cmake --build build
```

Run tests:

```bash
ctest --test-dir build --output-on-failure
```

## Important CMake Options

Core build switches exposed by the project:

- `QWEN3_SPEECH_BUILD_TESTS`
- `QWEN3_SPEECH_BUILD_CLI`
- `QWEN3_SPEECH_BUILD_GODOT`
- `QWEN3_SPEECH_BUILD_SHARED`
- `QWEN3_SPEECH_ENABLE_GGML`
- `QWEN3_SPEECH_ENABLE_METAL`
- `QWEN3_SPEECH_ENABLE_COREML`
- `QWEN3_SPEECH_ENABLE_CUDA`
- `QWEN3_SPEECH_ENABLE_VULKAN`
- `QWEN3_SPEECH_ENABLE_ONNX`
- `QWEN3_SPEECH_ENABLE_MMAP`
- `QWEN3_SPEECH_ENABLE_TIMING`

Examples:

CPU-focused build:

```bash
cmake -S . -B build \
  -DQWEN3_SPEECH_ENABLE_GGML=ON \
  -DQWEN3_SPEECH_ENABLE_METAL=OFF \
  -DQWEN3_SPEECH_ENABLE_CUDA=OFF \
  -DQWEN3_SPEECH_ENABLE_VULKAN=OFF
```

Timing-enabled build:

```bash
cmake -S . -B build -DQWEN3_SPEECH_ENABLE_TIMING=ON
```

Vulkan-enabled build:

```bash
cmake -S . -B build \
  -DQWEN3_SPEECH_ENABLE_GGML=ON \
  -DQWEN3_SPEECH_ENABLE_VULKAN=ON
```

Current behavior:

- enabling `QWEN3_SPEECH_ENABLE_VULKAN` builds a distinct Vulkan runtime context on top of ggml
- when that context registers successfully, the default backend preference order now tries Vulkan before plain GGML
- if Vulkan is compiled in but no usable Vulkan device is available, the library logs a warning and falls back to the non-Vulkan ggml path

## Test Coverage Today

The current checked-in suite covers unit, smoke, and integration tests:

- `test_manifest`
- `test_common`
- `test_mel_spectrogram`
- `test_stage_fallbacks`
- `test_backend_selector`
- `test_c_api`
- `test_tts_asr_roundtrip`

This means the repo currently validates:

- manifest parsing and serialization basics
- common runtime helpers
- mel spectrogram generation
- backend selection and artifact/backend compatibility rules
- deterministic fallback behavior for audio tokenizer, audio injection, and decoder stages
- C ABI creation and smoke behavior
- TTS -> ASR roundtrip data flow (offline, streaming, speaker-conditioned, multi-language, with aligner)

Without GGUF model files on disk, integration tests exercise fallback paths. When manifests point to real GGUF artifacts, the ASR side runs real inference through `src/asr/ref_impl/`.

## CLI Tools

The repo builds four adapter CLIs:

- `qwen3-tts-cli`
- `qwen3-asr-cli`
- `qwen3-align-cli`
- `qwen3-speech-bench`

Current CLI usage is manifest-driven.

All CLIs expose runtime backend selection at model-load time through:

- `--backend <list>`: comma-separated ordered backend preference list such as `vulkan,ggml` or `cpu`
- `--no-fallback`: require the requested backend order strictly instead of falling back to any other registered backend

The library C ABI exposes the same behavior through `qwen3_speech_backend_config_t` and the `*_model_create_with_backend_config(...)` entry points.

TTS:

```bash
./build/cli/qwen3-tts-cli \
  --manifest /path/to/tts-manifest.json \
  --text "hello world" \
  --output output.wav \
  --language en \
  --backend cpu \
  --no-fallback
```

ASR:

```bash
./build/cli/qwen3-asr-cli \
  --manifest /path/to/asr-manifest.json \
  --input input.wav \
  --language en \
  --backend vulkan,ggml
```

Notes:

- ASR CLIs use real GGUF inference when the manifest points to a valid GGUF artifact on disk
- TTS CLIs use deterministic fallback stubs (real GGUF TTS inference is not yet integrated)
- no checked-in manifests are shipped yet, so callers must supply their own manifest files

TTS -> ASR roundtrip testing and benchmarking are available as Claude Code skills (`/roundtrip-test` and `/roundtrip-bench`) that orchestrate the TTS and ASR CLIs above.

## Install

The project installs:

- public headers under `include/qwen3_speech/`
- `qwen3_speech_core`
- `qwen3_speech_c`
- CMake package files under the install tree

Example:

```bash
cmake -S . -B build -DCMAKE_INSTALL_PREFIX=$PWD/install
cmake --build build --target install
```

## Conversion And Validation Tooling

The `tools/` and `models/manifests/` layout exists for future first-party conversion workflows, but the repo does not yet ship its own conversion scripts.

For model download and GGUF conversion, see the `uv`-based workflow documented in `docs/real-inference-status.md`.
