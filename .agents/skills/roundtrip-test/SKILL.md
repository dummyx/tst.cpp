---
name: roundtrip-test
description: Run a TTS -> ASR roundtrip test using the CLI tools. Synthesizes text, transcribes the result, and compares against the original prompt.
argument-hint: "--tts-manifest <path> --asr-manifest <path> [--text <text>] [--language <code>] [--backend <list>]"
allowed-tools: Bash Read
---

# TTS -> ASR Roundtrip Test

Run a roundtrip test: synthesize text with TTS, transcribe the audio with ASR, then compare the ASR transcript against the original prompt.

## Arguments

Parse `$ARGUMENTS` for these flags:

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--tts-manifest <path>` | yes | | Path to TTS model manifest JSON |
| `--asr-manifest <path>` | yes | | Path to ASR model manifest JSON |
| `--text <text>` | no | `"This is a roundtrip test of text to speech and automatic speech recognition."` | Text to synthesize |
| `--language <code>` | no | `en` | Language code for both TTS and ASR |
| `--backend <list>` | no | `cpu` | Comma-separated backend preference list |

If required arguments are missing, ask the user for them before proceeding.

## Procedure

### 1. Build check

Verify the CLI binaries exist:

```bash
ls ./build/cli/qwen3-tts-cli ./build/cli/qwen3-asr-cli
```

If missing, ask the user whether to build first. Do not build without confirmation.

### 2. Synthesize with TTS

Run the TTS CLI to generate a WAV file in `/tmp`:

```bash
./build/cli/qwen3-tts-cli \
  --manifest <tts-manifest> \
  --text "<text>" \
  --output /tmp/roundtrip-test-output.wav \
  --language <language> \
  --backend <backend>
```

If TTS fails, report the error and stop.

### 3. Transcribe with ASR

Run the ASR CLI on the generated WAV:

```bash
./build/cli/qwen3-asr-cli \
  --manifest <asr-manifest> \
  --input /tmp/roundtrip-test-output.wav \
  --language <language> \
  --backend <backend>
```

Capture the transcript line from stdout (the line starting with `Transcript:`).

If ASR fails, report the error and stop.

### 4. Compare results

Compare the ASR transcript against the original prompt text:

- Normalize both strings: lowercase, strip leading/trailing whitespace, collapse internal whitespace, remove trailing punctuation.
- Compute a simple word-level match ratio: `matching_words / max(prompt_words, transcript_words)`.
- Report:
  - **Original prompt** (verbatim)
  - **ASR transcript** (verbatim)
  - **Detected language** (from ASR output)
  - **Word match ratio**
  - **PASS** if match ratio >= 0.7, **FAIL** otherwise
  - List any words that differ between prompt and transcript

### 5. Cleanup

Remove the temporary WAV file:

```bash
rm -f /tmp/roundtrip-test-output.wav
```

## Important notes

- ASR has a real GGUF inference path that activates when the manifest points to a valid GGUF file. TTS currently uses deterministic fallback stubs.
- When no GGUF files are present, both sides use fallback paths. The test still validates the full pipeline wiring but the transcript content comes from stub logic.
- State clearly in the output whether each side used real inference or fallback, based on the CLI stderr output.
