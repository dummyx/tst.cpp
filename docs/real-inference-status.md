# Real Inference Status

## Summary

### ASR: Real GGUF inference is implemented in-tree

The ASR pipeline has a complete real inference path under `src/asr/ref_impl/`:

- `gguf_loader.cpp` — loads GGUF weights with mmap support
- `audio_encoder.cpp` — real GGML graph-based audio encoding (conv2d, multi-head attention, layer norm)
- `audio_injection.cpp` — real audio-to-decoder projection
- `text_decoder.cpp` — real GGML graph-based transformer text decoding
- `qwen3_asr.cpp` — orchestrates the full inference pipeline
- `stream_session.cpp` — real streaming ASR with incremental decoding

The pipeline (`asr_pipeline.cpp`) tries the real path first via `reference_asr_.load()`. If the manifest points to a valid GGUF artifact on disk, real inference runs. If no GGUF is found, it falls back to deterministic stubs for testing.

### TTS: Not yet integrated

TTS stages (transformer, vocoder, speaker encoder, audio tokenizer) are deterministic fallback stubs. The API shape and stage boundaries are in place, but no GGUF loader or graph execution exists for TTS yet.

Real GGUF TTS inference has been validated with the upstream reference project `predict-woo/qwen3-tts.cpp`, confirming the integration path is feasible.

## What Was Validated

The following end-to-end workflow has already been exercised successfully outside this repo:

1. download original Hugging Face model snapshots
2. convert Qwen3-TTS, Qwen3-TTS-Tokenizer, and Qwen3-ASR to GGUF
3. build the reference TTS and ASR runtimes
4. synthesize speech with Qwen3-TTS
5. resample the generated WAV for ASR input
6. transcribe that audio with Qwen3-ASR

Observed round-trip prompt:

```text
This is a round trip test of Qwen three text to speech and automatic speech recognition.
```

Observed ASR transcript from the reference runtime:

```text
This is a round trip test of Quin three text to speech and automatic speech recognition.
```

That was close enough to confirm real model execution end to end. The obvious recognition miss was `Qwen` becoming `Quin`.

## What Still Needs Work

ASR real inference is in-tree. The remaining integration work is on the TTS side:

- GGUF artifact loading for TTS transformer, vocoder, audio tokenizer, and speaker encoder
- real tensor mapping and graph execution for TTS stages
- real streaming TTS execution rather than fallback event synthesis
- integration tests that run TTS against converted GGUF artifacts

## Reproducing The Validated Workflow

These commands are examples of the workflow that was successfully used. Keep them `uv`-based.

Download model snapshots:

```bash
uvx --from huggingface_hub hf download Qwen/Qwen3-ASR-0.6B --local-dir /tmp/hf-models/Qwen3-ASR-0.6B
uvx --from huggingface_hub hf download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir /tmp/hf-models/Qwen3-TTS-12Hz-0.6B-Base
uvx --from huggingface_hub hf download Qwen/Qwen3-TTS-Tokenizer-12Hz --local-dir /tmp/hf-models/Qwen3-TTS-Tokenizer-12Hz
```

Convert with the reference repos:

```bash
uv run --with torch --with safetensors /tmp/qwen3-asr.cpp/scripts/convert_hf_to_gguf.py \
  /tmp/hf-models/Qwen3-ASR-0.6B \
  --outfile /tmp/hf-models/qwen3-asr-0.6b-f16.gguf

uv run --with torch --with safetensors /tmp/qwen3-tts.cpp/scripts/convert_tokenizer_to_gguf.py \
  /tmp/hf-models/Qwen3-TTS-Tokenizer-12Hz \
  --outfile /tmp/hf-models/qwen3-tts-tokenizer-f16.gguf

uv run --with torch --with safetensors /tmp/qwen3-tts.cpp/scripts/convert_tts_to_gguf.py \
  /tmp/hf-models/Qwen3-TTS-12Hz-0.6B-Base \
  --outfile /tmp/hf-models/qwen3-tts-0.6b-f16.gguf
```

Build the reference runtimes:

```bash
cmake -S /tmp/qwen3-tts.cpp -B /tmp/qwen3-tts.cpp/build -DCMAKE_BUILD_TYPE=Release -DQWEN3_TTS_COREML=OFF
cmake --build /tmp/qwen3-tts.cpp/build --target qwen3-tts-cli

cmake -S /tmp/qwen3-asr.cpp -B /tmp/qwen3-asr.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/qwen3-asr.cpp/build --target qwen3-asr-cli
```

Run the round trip:

```bash
/tmp/qwen3-tts.cpp/build/qwen3-tts-cli \
  -m /tmp/hf-models \
  -t "This is a round trip test of Qwen three text to speech and automatic speech recognition." \
  -o /tmp/qwen3-tts-roundtrip.wav \
  -l en

ffmpeg -y -i /tmp/qwen3-tts-roundtrip.wav -ar 16000 -ac 1 /tmp/qwen3-tts-roundtrip-16k.wav

/tmp/qwen3-asr.cpp/build/qwen3-asr-cli \
  -m /tmp/hf-models/qwen3-asr-0.6b-f16.gguf \
  -f /tmp/qwen3-tts-roundtrip-16k.wav \
  -l en
```

## How TTS Real Inference Should Land

The ASR integration (`src/asr/ref_impl/`) provides the pattern for TTS:

1. add `src/tts/ref_impl/` with GGUF loader, transformer, vocoder, and tokenizer graph execution
2. add an adapter that connects to the existing TTS pipeline interface
3. try the real path first in `tts_pipeline.cpp`, fall back to stubs when no GGUF is present
4. preserve the current C ABI and capability checks
5. add reference and integration tests driven by manifests with real GGUF artifacts
6. keep the CLI layer thin and library-backed
