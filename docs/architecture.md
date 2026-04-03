# Architecture

## Design Goal

The library is the product. Every major design decision follows from that:

- core inference code must stay independent of host frameworks
- the C ABI is the long-lived boundary
- manifests describe model bundles instead of ad hoc file guessing
- offline and streaming paths are separate state machines
- capabilities are data, not assumptions

## High-Level Layout

```text
include/qwen3_speech/   Public contracts
src/common/             Status, logging, resampling, manifest parsing, threading
src/runtime/            Backend registry, probing, and backend adapters
src/tts/                Text tokenizer, prompt builder, speaker encoder, transformer, vocoder
src/asr/                Mel features, audio encoder, injection, decoder, aligner
src/c_api/              Opaque-handle ABI layer
cli/                    Thin adapters over the library API
```

## Object Lifetimes

The intended ownership model is:

- model objects own loaded weights and immutable metadata
- request/session objects own one-shot request state
- stream session objects own incremental state and event queues
- aligner models remain separate from ASR models

In the current codebase, the public headers already expose this split through `qwen3_speech_tts_model_t`, `qwen3_speech_tts_stream_t`, `qwen3_speech_asr_model_t`, and `qwen3_speech_asr_stream_t`.

## TTS Pipeline

The TTS stack is deliberately split into stages:

1. text tokenization
2. prompt construction
3. optional speaker conditioning
4. transformer speech-code generation
5. audio tokenizer or vocoder decode
6. streaming event packaging

Current in-tree behavior:

- prompt building is real and stage-local
- text tokenization uses a hand-coded GPT-2 pre-tokenizer and BPE merge engine; falls back to a deterministic byte-style path when tokenizer assets are absent
- transformer generation is deterministic fallback logic
- vocoder decode is deterministic fallback logic
- streaming uses structured events, but not true incremental model execution

Relevant implementation files:

- `src/tts/text_tokenizer.cpp`
- `src/tts/prompt_builder.cpp`
- `src/tts/speaker_encoder.cpp`
- `src/tts/transformer.cpp`
- `src/tts/audio_tokenizer.cpp`
- `src/tts/vocoder.cpp`
- `src/tts/tts_pipeline.cpp`
- `src/tts/tts_stream_session.cpp`

## ASR Pipeline

The ASR stack is also stage-oriented:

1. input normalization and resampling
2. mel spectrogram extraction
3. audio encoding
4. decoder-space audio injection
5. text decoding
6. result assembly and optional timestamp handling

Current in-tree behavior:

- resampling and mel feature extraction are real library components (mel spectrogram uses a radix-2 FFT with automatic power-of-2 padding for non-power-of-2 n_fft values)
- a complete real GGUF inference path exists under `src/asr/ref_impl/` — GGUF loading, audio encoder, audio injection, text decoder, and streaming session all run real GGML graphs when the manifest points to a valid GGUF artifact
- when no GGUF artifact is found in the manifest, the pipeline falls back to deterministic stub implementations for testing
- language metadata is carried structurally in the result object
- timestamp provenance exists in the public contract
- streaming ASR is supported through the ref_impl path with real incremental decoding
- streaming audio buffering uses offset-based consumption to avoid O(n) front-erase overhead

Relevant implementation files:

- `src/asr/ref_impl/gguf_loader.cpp` — GGUF weight loading with mmap support
- `src/asr/ref_impl/audio_encoder.cpp` — real GGML graph-based audio encoding
- `src/asr/ref_impl/audio_injection.cpp` — real audio-to-decoder projection
- `src/asr/ref_impl/text_decoder.cpp` — real GGML graph-based text decoding
- `src/asr/ref_impl/qwen3_asr.cpp` — orchestrates the real inference pipeline
- `src/asr/ref_impl/adapter.cpp` — adapter connecting ref_impl to the pipeline interface
- `src/asr/ref_impl/stream_session.cpp` — real streaming ASR session
- `src/asr/mel_spectrogram.cpp`
- `src/asr/asr_pipeline.cpp`
- `src/asr/asr_stream_session.cpp`
- `src/asr/forced_aligner.cpp`
- `src/asr/audio_encoder.cpp` — deterministic fallback (used when no GGUF present)
- `src/asr/text_decoder.cpp` — deterministic fallback
- `src/asr/audio_injection.cpp` — deterministic fallback

## Backend System

The backend layer is intended to separate policy from execution:

- `BackendConfig` expresses caller preference order and fallback policy
- `BackendRegistry` owns registered backends
- `BackendSelector` resolves a backend for a given manifest
- backend implementations stay under `src/runtime/`

The GGML backend initializes backend contexts and reports capability flags. For ASR, the `src/asr/ref_impl/` path loads real Qwen GGUF weights and executes GGML computation graphs through this backend. For TTS, the backend context is used but real weight loading and graph execution are not yet integrated.

## Manifest-First Loading

`ModelManifest` is the contract that separates logical model description from file names. It carries:

- model type
- variant and precision
- sample rate
- capability flags
- tensor naming version
- conversion provenance
- artifacts
- backend- or stage-specific metadata

This is already used by the in-tree pipeline loaders, even though no checked-in manifests are currently shipped in `models/manifests/`.

## C ABI Boundary

The C ABI is the boundary of record:

- opaque handles for models, streams, and embeddings
- versioned structs via `struct_size`
- explicit status codes
- explicit output ownership

The public headers in `include/qwen3_speech/` already follow that direction. The C++ wrappers in the same headers are convenience types over the same conceptual surface.

## Streaming Events

Streaming is modeled around structured events rather than host polling of internal buffers. The public event types include:

- started
- audio chunk
- progress
- warning
- finished
- cancelled
- failed
- partial result
- final result
- utterance boundary

The event structure is intentionally generic so higher-level bindings such as a Godot adapter can translate it without taking dependencies on core internals.

Pointer lifetime contract for stream events: `audio_data` and `text` pointers in pulled events are valid for the lifetime of the stream session. Callers must copy the data if they need it beyond the next `pull_event()` or `stream_destroy()` call.

## Current Status

ASR has a complete real inference path:

- GGUF weight loading with mmap support (`src/asr/ref_impl/gguf_loader.cpp`)
- real GGML computation graphs for audio encoding, injection, and text decoding
- real streaming ASR session
- the pipeline automatically uses the real path when the manifest points to a valid GGUF artifact, and falls back to deterministic stubs otherwise

TTS does not yet have a real GGUF inference path — transformer generation, vocoder decode, speaker encoding, and audio tokenization are deterministic fallback stubs. The TTS API shape and stage boundaries are in place for integration.

See `docs/real-inference-status.md` for reproduction steps and validation history.
