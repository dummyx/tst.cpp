# Model Manifests

## Why Manifests Exist

The runtime is designed to load model bundles by manifest, not by guessing file names in a directory. A manifest tells the library:

- what kind of model the bundle represents
- which artifacts belong to it
- what precision and sample rate it expects
- which capabilities the bundle exposes
- what metadata specific stages need during setup
- which conversion tool produced it

This keeps loader behavior explicit and testable.

## Parsed Top-Level Fields

The current `ModelManifest` parser understands these top-level fields:

- `model_id`
- `model_type`
- `variant`
- `precision`
- `sample_rate`
- `capabilities`
- `tensor_naming_version`
- `conversion_tool`
- `conversion_commit`
- `artifacts`
- `metadata`

Supported `model_type` values:

- `tts`
- `asr`
- `aligner`
- `audio_tokenizer`

Supported `precision` values:

- `f32`
- `f16`
- `q8_0`
- `q4_0`
- `q4_1`

## Capability Names

Capability names are stored as strings in the manifest and mapped into bit flags by the runtime.

Supported capability strings today:

- `voice_clone`
- `speaker_embedding_extract`
- `speaker_embedding_reuse`
- `voice_design`
- `custom_voice`
- `instruction_control`
- `streaming_tts`
- `audio_tokenizer_encode`
- `audio_tokenizer_decode`
- `language_detection`
- `timestamps`
- `forced_alignment`
- `streaming_asr`
- `batch_inference`

These are model capabilities, not backend capabilities.

## Artifact Entries

Each entry in `artifacts` is an object with these fields:

- `logical_name`
- `filename`
- `format`
- `backend_hint`

Example meanings:

- `logical_name`: stable role in the bundle such as `transformer`, `vocoder`, or `tokenizer`
- `filename`: artifact file relative path or expected filename
- `format`: container format such as `gguf`, `coreml`, or `onnx`
- `backend_hint`: intended backend consumer such as `ggml`, `coreml`, or `onnx`

## Metadata Keys Used By Current Code

The manifest metadata map is intentionally open-ended, but the current in-tree runtime already reads specific keys. All numeric metadata values are parsed with `safe_stoi_range` and clamped to the listed valid range.

ASR mel and stage setup:

- `n_fft` — FFT window size (valid: 2–65536)
- `hop_length` — hop between frames (valid: 1–65536)
- `n_mels` — mel filter bank count (valid: 1–4096)
- `encoder_dim` — audio encoder output dimension (valid: 1–65536)
- `decoder_dim` — text decoder hidden dimension (valid: 1–65536)
- `n_audio_tokens` — projected audio token count for injection (valid: 0–1000000)
- `vocab_size` — decoder vocabulary size (valid: 1–1000000)
- `n_decoder_layers` — number of decoder transformer layers (valid: 1–1024)
- `n_heads` — number of attention heads (valid: 1–1024)
- `max_length` — maximum decoder sequence length (valid: 1–1000000)
- `bos_token_id` — beginning-of-sequence token ID
- `eos_token_id` — end-of-sequence token ID
- `pad_token_id` — padding token ID

Audio tokenizer setup:

- `codebook_size`
- `n_codebooks`
- `frame_rate`

If these keys are omitted, stage modules either use defaults or degrade to current fallback behavior. Malformed or out-of-range values are clamped silently rather than causing a crash.

## Example TTS Manifest

```json
{
  "model_id": "qwen3-tts-0.6b-f16",
  "model_type": "tts",
  "variant": "0.6b-base",
  "precision": "f16",
  "sample_rate": 24000,
  "capabilities": [
    "instruction_control",
    "speaker_embedding_extract",
    "speaker_embedding_reuse",
    "streaming_tts"
  ],
  "tensor_naming_version": 1,
  "conversion_tool": "convert_tts_to_gguf.py",
  "conversion_commit": "fill-me-in",
  "artifacts": [
    {
      "logical_name": "transformer",
      "filename": "qwen3-tts-0.6b-f16.gguf",
      "format": "gguf",
      "backend_hint": "ggml"
    },
    {
      "logical_name": "audio_tokenizer",
      "filename": "qwen3-tts-tokenizer-f16.gguf",
      "format": "gguf",
      "backend_hint": "ggml"
    }
  ],
  "metadata": {
    "language_default": "zh"
  }
}
```

## Example ASR Manifest

```json
{
  "model_id": "qwen3-asr-0.6b-f16",
  "model_type": "asr",
  "variant": "0.6b",
  "precision": "f16",
  "sample_rate": 16000,
  "capabilities": [
    "language_detection",
    "timestamps"
  ],
  "tensor_naming_version": 1,
  "conversion_tool": "convert_hf_to_gguf.py",
  "conversion_commit": "fill-me-in",
  "artifacts": [
    {
      "logical_name": "decoder_stack",
      "filename": "qwen3-asr-0.6b-f16.gguf",
      "format": "gguf",
      "backend_hint": "ggml"
    }
  ],
  "metadata": {
    "n_fft": "400",
    "hop_length": "160",
    "n_mels": "80",
    "encoder_dim": "1280",
    "decoder_dim": "896",
    "n_audio_tokens": "64",
    "vocab_size": "151936"
  }
}
```

## Example Audio Tokenizer Manifest

```json
{
  "model_id": "qwen3-tts-tokenizer-12hz-f16",
  "model_type": "audio_tokenizer",
  "variant": "12hz",
  "precision": "f16",
  "sample_rate": 24000,
  "capabilities": [
    "audio_tokenizer_encode",
    "audio_tokenizer_decode"
  ],
  "tensor_naming_version": 1,
  "conversion_tool": "convert_tokenizer_to_gguf.py",
  "conversion_commit": "fill-me-in",
  "artifacts": [
    {
      "logical_name": "audio_tokenizer",
      "filename": "qwen3-tts-tokenizer-f16.gguf",
      "format": "gguf",
      "backend_hint": "ggml"
    }
  ],
  "metadata": {
    "codebook_size": "256",
    "n_codebooks": "8",
    "frame_rate": "50"
  }
}
```

## Guidance

- Keep artifact roles stable even if filenames change.
- Use capabilities to describe what the bundle can do, not what the caller hopes it can do.
- Record conversion provenance so runtime bugs can be traced back to converter versions.
- Add stage-specific metadata keys deliberately and document them when new loaders depend on them.
