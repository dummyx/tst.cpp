# AGENTS.md

Coding conventions, architecture rules, and implementation constraints for this repository.

This repository is a library-first, multi-platform speech stack for Qwen3-TTS and Qwen3-ASR. It must support:

- Text-to-speech, including streaming, offline synthesis, speaker conditioning, and future voice-design/custom-voice variants.
- Speech-to-text, including offline transcription, streaming transcription, language detection, and optional forced alignment.
- Multiple compute backends with runtime selection and capability-based fallback.
- Embedding into a Godot GDExtension without coupling the core runtime to Godot headers or object lifetimes.
- A stable C ABI for bindings, plus thin C++ wrappers.

The core principle is simple: the library is the product; CLIs, demos, and bindings are adapters.

## Product goals

1. Build an embeddable runtime, not a monolithic executable.
2. Keep model logic, backend logic, and host-framework glue strictly separated.
3. Make offline and streaming APIs first-class from day one.
4. Treat model capabilities and backend capabilities as data, not assumptions.
5. Preserve deterministic and testable component boundaries.
6. Keep Python out of runtime inference. Python is allowed for conversion, validation, and test-data generation only.
7. When Python-side tooling is needed, invoke it through `uv run` or `uvx`; do not add direct `pip` or bare `python` workflows to repo scripts or docs.

## Non-goals

- No Godot-specific types in the core library.
- No file-path-only public APIs for core inference.
- No platform-specific audio I/O in the runtime core.
- No hidden singletons for backend state, thread pools, or model registries.
- No ABI-breaking use of STL, exceptions, or templates in the C boundary.

## Repository layout

Use this layout unless there is a compelling reason to change it.

```text
qwen3-speech/
  cmake/
  docs/
  third_party/
  tools/
    convert/
    validate/
    benchmark/
  models/
    manifests/
  include/
    qwen3_speech/
      version.h
      status.h
      audio_buffer.h
      model_manifest.h
      backend.h
      tts.h
      asr.h
      aligner.h
      tokenizer.h
      stream.h
  src/
    common/
      status.cpp
      logging.cpp
      audio_format.cpp
      resampler.cpp
      model_manifest.cpp
      mmap_file.cpp
      thread_pool.cpp
      cancellation.cpp
      progress.cpp
      safe_parse.h
    runtime/
      backend_registry.cpp
      backend_selector.cpp
      ggml/
      coreml/
      metal/
      cuda/
      vulkan/
      onnx/
    tts/
      text_tokenizer.cpp
      speaker_encoder.cpp
      transformer.cpp
      vocoder.cpp
      prompt_builder.cpp
      tts_pipeline.cpp
      tts_stream_session.cpp
      audio_tokenizer.cpp
    asr/
      mel_spectrogram.cpp
      audio_encoder.cpp
      text_decoder.cpp
      audio_injection.cpp
      asr_pipeline.cpp
      asr_stream_session.cpp
      forced_aligner.cpp
      ref_impl/
        gguf_loader.cpp
        audio_encoder.cpp
        audio_injection.cpp
        text_decoder.cpp
        qwen3_asr.cpp
        adapter.cpp
        stream_session.cpp
        mel_spectrogram.cpp
        stream_text_assembly.h
        text_normalization.h
        timing.h
    c_api/
      qwen3_speech_c.cpp
      qwen3_tts_c.cpp
      qwen3_asr_c.cpp
      qwen3_aligner_c.cpp
  bindings/
    godot/
      src/
      include/
      SConstruct or CMake glue
  cli/
    qwen3-tts-cli/
    qwen3-asr-cli/
    qwen3-align-cli/
    qwen3-speech-bench/
  tests/
    unit/
    reference/
    integration/
    abi/
    performance/
```

Rules:

- `src/common` contains reusable infrastructure with no model-specific dependencies.
- `src/runtime` contains backend adapters and backend selection logic only.
- `src/tts` and `src/asr` contain model logic and pipeline orchestration.
- `src/c_api` is the only stable ABI layer.
- `bindings/godot` must depend on the C API, not on internal C++ headers.
- `cli` must not introduce functionality that does not exist in the library.

## Architecture rules

### 1. Split by pipeline stage

Keep stage boundaries explicit.

TTS stages:

- text tokenization
- optional speaker conditioning / speaker embedding extraction
- prompt building / conditioning assembly
- transformer speech-code generation
- tokenizer/vocoder decode
- optional streaming chunk packaging

ASR stages:

- audio normalization / resampling
- feature extraction
- audio encoder
- decoder
- optional language detection result normalization
- optional forced alignment
- optional streaming partial/final result assembly

Never merge unrelated stages into a single god object merely because a CLI calls them in sequence.

### 2. Keep offline and streaming state separate

Do not overload one class to manage both offline inference and a streaming state machine.

Required pattern:

- `TTSModel` / `ASRModel` own loaded weights and immutable model metadata.
- `TTSSession` / `ASRSession` own request-scoped state.
- `TTSStreamSession` / `ASRStreamSession` own incremental state, rolling context, partial outputs, and cancellation.
- `ForcedAlignerModel` is separate from `ASRModel`.

### 3. The aligner is optional

Forced alignment must be a separate model and separate capability.

Rules:

- ASR transcription must not require an aligner.
- Timestamp quality/features may differ between plain ASR and aligner-backed alignment.
- UI layers must be able to hide timestamp functionality when no aligner is present.
- Streaming ASR must not pretend to support aligner-quality timestamps if the backend cannot provide them.

### 4. Model capability system is mandatory

Do not hardcode assumptions like “all TTS models support voice clone” or “all ASR backends support streaming timestamps”.

Every loaded model bundle must expose a capability set such as:

```text
voice_clone
speaker_embedding_extract
speaker_embedding_reuse
voice_design
custom_voice
instruction_control
streaming_tts
audio_tokenizer_encode
audio_tokenizer_decode
language_detection
timestamps
forced_alignment
streaming_asr
batch_inference
```

Every backend must expose a capability set such as:

```text
cpu
metal
coreml
cuda
vulkan
onnx
graph_scheduler
mixed_precision
mmap_weights
streaming_supported
batch_supported
partial_results_supported
```

All public APIs must validate requested operations against capabilities and return a structured error when unsupported.

### 5. Separate model bundle description from file names

Do not scatter hardcoded filenames throughout the codebase.

Use a manifest object that describes:

- logical model type
- variant name
- precision
- tokenizer/vocoder/auxiliary artifacts
- backend-specific sidecars
- sample rate expectations
- feature flags
- tensor naming schema version
- conversion provenance

The runtime should load by manifest first, not by “guess filenames in this directory”.

## Public API and ABI rules

### C ABI is the boundary of record

The C ABI is the long-lived integration contract.

Rules:

- Use opaque handles for models, sessions, streams, audio tokenizers, and speaker embeddings.
- Use versioned structs with a `struct_size` field.
- Never expose STL containers, exceptions, templates, or C++ ownership semantics across the ABI.
- Return error codes plus optional last-error string retrieval.
- All output buffers must have explicit ownership rules.
- Default parameters must be created by `*_default_params(...)` functions.
- Export symbols explicitly and keep symbol visibility hidden by default.

Recommended pattern:

- `qwen3_speech_model_create_*`
- `qwen3_speech_session_create_*`
- `qwen3_speech_stream_create_*`
- `qwen3_speech_*_process(...)`
- `qwen3_speech_*_pull_event(...)`
- `qwen3_speech_*_destroy(...)`

### C++ wrappers must be thin

Public C++ wrappers may exist, but they are convenience layers over the C ABI or over stable internal interfaces. They must not add hidden behavior or incompatible ownership rules.

### File I/O belongs in helpers, not in the core contract

Core inference APIs must accept memory buffers and metadata.

Good:

- float PCM buffers
- integer token buffers
- UTF-8 text
- manifest/config objects

Allowed only as convenience helpers:

- WAV/FLAC/OGG loading
- file save helpers
- directory scanning

## GDExtension rules

### 1. Godot is an adapter, not a dependency of the core

The runtime core must compile with zero Godot includes.

Rules:

- No `godot_cpp` headers in `include/` or `src/` outside `bindings/godot`.
- No `godot::String`, `Variant`, `PackedFloat32Array`, or `Ref<>` in core code.
- No dependence on Godot allocator, thread primitives, logging, or object lifetimes in core code.

### 2. Use the C ABI for the Godot binding

The Godot module should be a thin wrapper over the C API.

Reasons:

- clearer ownership
- reduced ABI fragility
- easier reuse by other engines and scripting languages
- cleaner symbol boundaries on Windows/macOS/Linux

### 3. Never touch Godot objects from worker threads

Rules:

- Inference runs on library-owned or host-provided worker threads.
- Background threads may enqueue results, but only the Godot main thread may mutate Godot objects or emit signals that require thread affinity.
- The binding must marshal callbacks/events onto the main thread explicitly.

### 4. No borrowed Godot memory after the call returns

If audio/text/tensor data comes from Godot containers, copy it or retain it through an owned backing store. Do not store raw pointers into Godot-managed arrays across asynchronous work.

### 5. Design Godot-facing classes around resources and sessions

Recommended binding surface:

- `QwenSpeechModel` resource: model bundle and settings
- `QwenTTSSession` object: one synthesis workflow
- `QwenASRSession` object: one transcription workflow
- `QwenASRStream` object: incremental microphone/file stream
- `QwenSpeakerProfile` resource: reusable speaker embedding

Keep the Godot API explicit. Loading, warmup, unload, start stream, push audio, poll events, and cancel should all be deliberate operations.

### 6. Main-thread responsiveness is a hard requirement

Blocking model loads or long inference on the render/main thread is a bug unless a method is explicitly documented as synchronous and the caller opted into it.

## Backend system rules

### 1. Backend abstraction must be per-component capable

Different pipeline stages may use different backends.

Examples:

- TTS transformer may use GGML+Metal.
- A code predictor sidecar may use CoreML.
- The vocoder may run on CPU if a GPU backend is unavailable.
- ASR mel feature extraction may remain CPU-only.

Do not force a single monolithic backend choice across all stages unless the request explicitly requires it.

### 2. Runtime probing and fallback order must be explicit

Use backend preference lists, not hidden heuristics.

For example:

```text
IGPU -> GPU -> ACCEL -> CPU
```

But treat this as policy, not a hardcoded universal truth. The caller must be able to override:

- preferred backend order
- allow/disallow fallback
- deterministic mode
- low-memory mode
- backend-specific knobs

### 3. Sidecar backends are first-class

Support backend-specific auxiliary artifacts such as CoreML packages without making them mandatory on non-Apple platforms.

Rules:

- missing sidecar artifact should degrade gracefully when fallback is allowed
- model manifest must describe sidecar requirements
- tests must verify both sidecar-enabled and sidecar-disabled code paths

### 4. Backend code must not leak upward

Never put Metal/CoreML/CUDA/Vulkan types in public headers outside backend-specific internal modules.

### 5. New backends must pass parity tests

A backend is not complete because it builds. It is complete when it passes:

- unit tests
- reference/golden tests
- integration tests
- performance sanity checks
- fallback behavior tests

## Audio and data model

### Canonical in-memory formats

Use canonical formats inside the library.

- TTS waveform output: float32 mono PCM, canonical sample rate declared by the model bundle.
- STT waveform input: float32 mono PCM, canonical sample rate declared by the model bundle.
- Timestamps: seconds in `double` at public boundaries.
- Text: UTF-8.
- Tokens/codes: signed 32-bit integers unless the model requires otherwise.

### Resampling and channel conversion

The library may provide helpers, but conversion must be explicit and testable.

Rules:

- Never silently reinterpret stereo as mono without a documented policy.
- Never silently assume the input sample rate is correct.
- Always store actual input metadata in results/events for debugging.

### Streaming chunk semantics

For streaming APIs, define chunk semantics clearly:

- input chunk sample count
- overlap/lookback policy
- minimum latency target
- partial vs final events
- flush/end-of-stream behavior
- cancellation behavior

## TTS-specific rules

### 1. Speaker conditioning is a separate subsystem

Do not entangle speaker embedding extraction with text synthesis internals.

Required APIs:

- extract speaker embedding from audio
- serialize/deserialize speaker embedding
- synthesize using precomputed speaker embedding
- optionally build transcript-conditioned clone prompts for models that need them

### 2. Prompt building must be its own module

Qwen3-TTS variants do not all use the same conditioning strategy. Keep these responsibilities separate:

- role/control tokens
- language selection
- speaker embedding placement
- transcript-conditioned clone prompt construction
- instruction/voice-design prompt construction
- BOS/EOS/pad handling

### 3. Expose audio tokenizer encode/decode separately

The speech tokenizer is useful beyond end-to-end TTS. Make encode/decode available as its own API and model capability.

### 4. Streaming TTS must produce structured events

Do not make the host poll raw internal buffers.

Emit events such as:

- synthesis started
- audio chunk ready
- frame/code progress
- warning/fallback occurred
- synthesis finished
- synthesis cancelled
- synthesis failed

## ASR-specific rules

### 1. Language detection is part of the result contract

If the model/backend can detect language, expose it as structured metadata rather than burying it in transcript text.

### 2. Partial and final results are distinct types

Streaming ASR must differentiate:

- unstable partial hypothesis
- stable partial hypothesis
- final transcript segment
- utterance boundary

### 3. Alignment is not decoding

Keep forced alignment APIs separate from transcription APIs even if a convenience function chains them.

Good pattern:

- `transcribe(...)`
- `align(audio, text, language, ...)`
- `transcribe_and_align(...)` convenience wrapper

### 4. Timestamp provenance must be explicit

A result must indicate whether timestamps come from:

- decoder-native timestamps
- forced aligner
- heuristic chunk timing

Do not present them as equivalent.

## Model loading and memory management

### 1. Model objects are heavy and reusable

Load models once; create many sessions.

Rules:

- loaded model state should be immutable after successful initialization
- request/session state must be separate from weight state
- unloading must be explicit and deterministic

### 2. Use memory mapping where supported

Prefer mmap-backed weight loading when it is safe and beneficial, but wrap it in RAII and always provide a non-mmap fallback.

### 3. Make ownership obvious

Every resource type must have one clear owner:

- mapped file
- backend buffers
- schedulers
- KV caches
- scratch buffers
- callback state
- output buffers

### 4. Low-memory mode must be intentional

If low-memory mode changes behavior, performance, or feature availability, surface that explicitly in configuration and results.

## Threading and cancellation

### 1. Thread-safety must be documented per type

Every public type must declare one of:

- thread-safe
- thread-compatible (one thread at a time)
- thread-confined

Default assumption for sessions: thread-confined.
Default assumption for immutable loaded models: thread-compatible for concurrent session creation if backend permits.

### 2. Cancellation is mandatory for long operations

All long-running operations must accept a cancellation token or equivalent handle.

Cancellation must be:

- cooperative
- safe to call from another thread
- guaranteed to leave the session in a documented terminal state

### 3. Progress callbacks must be structured

Progress callbacks must include:

- stage
- percent or normalized progress
- optional message
- request/session identifier
- thread/execution context semantics

Do not use progress callbacks as a substitute for streaming events.

## Build system rules

### 1. CMake is the source of truth

The build must be library-centric and export installable targets.

Required top-level options:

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

### 2. Do not assume vendored-only dependencies

Support at least one of the following for backend dependencies:

- vendored submodule
- `FetchContent`
- system package / prebuilt SDK

The top-level build must not assume one exact relative path for third-party libraries.

### 3. Keep install/export support healthy

Export:

- core targets
- C API target
- headers
- version file
- pkg-config or CMake package config if feasible

### 4. Treat platform-specific source sets as optional modules

Examples:

- Objective-C++ files only under Apple/CoreML or Apple/Metal code paths
- backend stubs for unsupported platforms
- compile definitions only at target scope

## Testing strategy

### 1. Unit tests at stage boundaries

Every pipeline stage needs direct tests.

Examples:

- tokenizer
- mel feature extraction
- speaker embedding extraction
- transformer step/prefill
- vocoder decode
- forced aligner tokenization
- manifest parsing
- backend selection

### 2. Reference tests are mandatory

Maintain golden/reference tests against authoritative outputs.

Rules:

- stage-level parity tests are more valuable than waveform-only comparisons
- binary blobs may be gitignored if large, but metadata and generation scripts should be tracked
- reference generation scripts must be reproducible and versioned

### 3. Integration tests must validate real workflows

At minimum:

- offline TTS text -> waveform
- offline voice-clone TTS using precomputed embedding
- speech tokenizer encode -> decode roundtrip
- offline ASR audio -> text
- ASR + aligner audio/text -> timestamps
- C API smoke tests
- Godot binding smoke tests on supported CI runners where feasible

### 4. ABI tests are required

Any change to the C ABI requires:

- explicit version review
- layout validation
- symbol export validation
- compatibility notes in changelog

### 5. Performance tests must be automated

Track:

- model load time
- first-token / first-audio-chunk latency
- steady-state streaming latency
- tokens/frames per second
- peak RSS / GPU memory
- fallback penalties

Performance tests should alert on regressions but should not hardcode one machine’s absolute numbers as universal truth.

Rules:

- Never present timings from placeholder, mock, synthetic, deterministic fallback, or otherwise non-real inference paths as model benchmarks.
- Every reported benchmark must state exactly which code path ran: real model inference, fallback path, synthetic harness, or stage-only microbenchmark.
- If a benchmark exercises a fallback path for diagnostic reasons, label it as fallback-only and keep it separate from real model performance claims.
- If the runtime is not yet doing real inference for a requested workflow, say so plainly and do not substitute a synthetic number as if it validated the requested work.

## Logging, profiling, and diagnostics

### 1. Core library must not spam stdout/stderr

Use a pluggable logger interface with levels and categories.

### 2. Timing instrumentation must be structured

Support compile-time and runtime timing/profiling modes.

Record separate timings for:

- load
- tokenize
- feature extraction
- encode
- decode/generate
- alignment
- audio decode
- end-to-end total

### 3. Diagnostic dumps must be opt-in

Never dump tokens, logits, or audio to disk unless a debug flag explicitly requests it.

## Documentation rules

- Keep docs honest about current implementation status, especially around fallback behavior versus real model inference.
- Document capabilities, unsupported combinations, and backend fallback behavior explicitly.
- When adding model conversion or validation workflows, provide `uv`-based commands rather than `pip` or bare `python`.
- Prefer architecture and API docs that follow the library boundary, not CLI-first explanations.
- Do not describe fallback, placeholder, mock, or synthetic behavior as “working”, “verified”, “benchmarked”, or “complete” for a real model feature unless the text explicitly says it is a fallback-only implementation.

## Validation and verification rules

- Verification must match the thing being claimed. Real inference, backend support, conversion, streaming, and benchmark claims require direct validation of that exact path.
- Never use placeholder, mock, deterministic fallback, stub, or synthetic outputs as evidence that real functionality works.
- Never report a build-only result as runtime support, and never report a runtime smoke test as parity, quality, or performance validation.
- When verification covers only a subset of the requested work, state the exact validated boundary and the exact unvalidated remainder.
- If a result is inferred rather than directly tested, label it as an inference instead of presenting it as a verified fact.
- If a prior assumption or shortcut turns out to be wrong, correct the record explicitly before proceeding.
- When a hard issue or unclear failure is encountered, first read the relevant documentation, inspect the relevant source code, and search for external hints before improvising a fix.

## Error handling rules

### Internal C++

Prefer `Status` / `Result<T>`-style returns for new code.

Rules:

- no exception-based control flow in the runtime core
- no silent fallback on correctness-sensitive failures
- include stage, backend, and artifact details in errors

### C ABI

Use error codes plus optional string retrieval.

Rules:

- error strings must remain valid until the next call on the same handle or until handle destruction
- do not require the caller to parse human strings for program logic

## Coding conventions

- Standard: C++17 unless a target-specific module explicitly requires more.
- Prefer RAII for buffers, mappings, schedulers, and session state.
- `snake_case` for functions, variables, and files.
- `PascalCase` for public C++ types.
- `SCREAMING_SNAKE_CASE` for macros and fixed compile-time constants.
- Public headers must be minimal and stable.
- Keep backend-private headers out of installed include directories.
- Avoid cyclic dependencies between `tts`, `asr`, `runtime`, and `common`.

### Header policy

- Installed headers expose contracts, not implementation detail.
- Internal headers may be richer but should still avoid leaking third-party platform-specific types upward.

### Include policy

- Prefer forward declarations where practical.
- Keep transitive includes under control.
- Do not include Godot headers outside `bindings/godot`.

## Performance rules

- Profile before optimizing.
- Reuse schedulers, caches, and scratch buffers when safe.
- Do not rebuild graphs unnecessarily in tight loops if a backend supports reuse.
- Keep host-device copies explicit and measurable.
- Benchmark each fallback path separately.
- Optimize for first-chunk latency in streaming APIs and throughput in offline batch APIs; these are different goals.
- Keep fallback-path benchmarks and real-inference benchmarks in separate reporting lanes; do not mix or compare them as if they measure the same thing.

## Security and robustness

- Validate manifests before loading models.
- Validate tensor shapes, metadata versions, and token IDs on load.
- Treat model files and audio input as untrusted data.
- Guard all allocations against overflow and absurd dimensions.
- Bound streaming queues and callback backpressure.
- Never assume UTF-8 input is valid; validate or sanitize before tokenization.
- Use `safe_stoi` / `safe_stoi_range` from `src/common/safe_parse.h` instead of bare `std::stoi` when parsing manifest metadata or untrusted numeric strings. Bare `std::stoi` throws on invalid or out-of-range input, which violates the no-exception control-flow rule and can crash the process on malformed manifests.

## Common pitfalls to avoid

- Do not couple the Godot binding to internal C++ classes.
- Do not hardcode one exact Qwen3 model variant into shared abstractions.
- Do not blur model capability with backend capability.
- Do not make file-path APIs the only public path.
- Do not emit timestamps without indicating their provenance.
- Do not keep borrowed host memory across async boundaries.
- Do not introduce a backend-specific fast path without a tested fallback path.
- Do not change tensor naming/layout without updating conversion tools and reference tests.
- Do not make streaming APIs poll hidden global state.
- Do not present fallback-path outputs, synthetic outputs, or partial validation as proof that the requested real feature is complete.

## What to preserve from upstream implementation patterns

When working on this repo, preserve these proven patterns:

- Componentized pipeline stages with direct tests.
- Runtime backend selection with explicit fallback.
- Optional auxiliary backend artifacts through sidecars.
- Deterministic reference testing where exact parity is realistic.
- Compile-time controllable timing instrumentation.
- Memory-mapped model loading when supported.
- Speaker embedding extraction and reuse as separate APIs.
- Forced alignment as a separate model and feature.

## Preferred implementation order for new work

When adding a major feature, follow this order:

1. Define public capability and config structures.
2. Add manifest support if new artifacts are required.
3. Add or extend internal stage modules.
4. Add C ABI surface.
5. Add CLI/demo coverage.
6. Add Godot binding surface.
7. Add unit/reference/integration/performance tests.
8. Document feature flags, fallbacks, and unsupported combinations.

## Contribution checklist

Before merging any substantial change, verify:

- architecture boundaries remain intact
- C ABI compatibility is preserved or deliberately versioned
- Godot binding does not bypass the C API
- tests cover both success and fallback paths
- manifest and conversion tooling are updated together
- docs mention capability or behavior changes
- docs explain any newly introduced fallback or real-inference boundary
- timing/performance impact is measured for hot paths
- any claimed verification or benchmark result was produced by the exact path being claimed, with fallback-only results labeled as such

## Commit conventions

Use conventional commits.

Recommended scopes:

- `common`
- `runtime`
- `ggml`
- `metal`
- `coreml`
- `cuda`
- `vulkan`
- `onnx`
- `tts`
- `asr`
- `aligner`
- `c_api`
- `godot`
- `tests`
- `docs`
- `build`
- `tools`

Examples:

- `feat(tts): add speaker embedding serialization API`
- `fix(asr): preserve language metadata in streaming final events`
- `refactor(runtime): split backend probing from session creation`
- `build(godot): isolate extension target from core install set`
- `test(c_api): add ABI layout checks for versioned params structs`

## Final rule

When there is tension between convenience for one executable and cleanliness of the library boundary, choose the library boundary.
