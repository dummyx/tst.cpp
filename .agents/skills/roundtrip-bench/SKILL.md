---
name: roundtrip-bench
description: Benchmark TTS -> ASR roundtrip latency using the CLI tools. Runs multiple iterations, measures per-leg and total timing, and verifies transcript accuracy.
argument-hint: "--tts-manifest <path> --asr-manifest <path> [--text <text>] [--iterations <n>] [--language <code>] [--backend <list>]"
allowed-tools: Bash Read
---

# TTS -> ASR Roundtrip Benchmark

Run multiple TTS -> ASR roundtrips, measure execution time for each leg, compute aggregate statistics, and verify transcript accuracy.

## Arguments

Parse `$ARGUMENTS` for these flags:

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--tts-manifest <path>` | yes | | Path to TTS model manifest JSON |
| `--asr-manifest <path>` | yes | | Path to ASR model manifest JSON |
| `--text <text>` | no | `"This is a roundtrip benchmark of text to speech and automatic speech recognition."` | Text to synthesize |
| `--iterations <n>` | no | `5` | Number of timed iterations |
| `--warmup <n>` | no | `1` | Warmup iterations (not timed) |
| `--language <code>` | no | `en` | Language code for both TTS and ASR |
| `--backend <list>` | no | `cpu` | Comma-separated backend preference list |

If required arguments are missing, ask the user for them before proceeding.

## Procedure

### 1. Build check

Verify the CLI binaries exist:

```bash
ls ./build/cli/qwen3-tts-cli ./build/cli/qwen3-asr-cli
```

If missing, ask the user whether to build first.

### 2. Warmup iterations

Run `<warmup>` iterations silently to warm caches and JIT paths. Use the same procedure as timed iterations below but discard the results. Report only that warmup completed.

### 3. Timed iterations

For each of `<iterations>` iterations:

**a) TTS leg** -- measure wall-clock time:

```bash
time ./build/cli/qwen3-tts-cli \
  --manifest <tts-manifest> \
  --text "<text>" \
  --output /tmp/roundtrip-bench-iter-N.wav \
  --language <language> \
  --backend <backend>
```

Use bash `time` or capture timestamps with `date +%s%N` before and after. Extract the `real` time in milliseconds.

**b) ASR leg** -- measure wall-clock time:

```bash
time ./build/cli/qwen3-asr-cli \
  --manifest <asr-manifest> \
  --input /tmp/roundtrip-bench-iter-N.wav \
  --language <language> \
  --backend <backend>
```

Capture the transcript and the `real` time in milliseconds.

**c) Record per-iteration data:**
- TTS latency (ms)
- ASR latency (ms)
- Total roundtrip latency (ms)
- ASR transcript text
- Word match ratio vs original prompt

If an iteration fails, record it as FAILED and continue to the next.

### 4. Compute aggregate statistics

From all successful iterations, compute:

- **TTS**: mean, min, max (ms)
- **ASR**: mean, min, max (ms)
- **Total roundtrip**: mean, min, max (ms)
- **Transcript accuracy**: mean word match ratio across iterations

### 5. Report results

Print a structured report with:

```
== Roundtrip Benchmark Results ==
Prompt:     "<text>"
Language:   <language>
Backend:    <backend>
Iterations: <successful> / <total> (+ <warmup> warmup)
Path:       <real inference | fallback> (based on CLI stderr)

Per-iteration:
  [1] tts=XXXms  asr=XXXms  total=XXXms  match=0.XX  transcript="..."
  [2] tts=XXXms  asr=XXXms  total=XXXms  match=0.XX  transcript="..."
  ...

Aggregate:
  TTS:   mean=XXXms  min=XXXms  max=XXXms
  ASR:   mean=XXXms  min=XXXms  max=XXXms
  Total: mean=XXXms  min=XXXms  max=XXXms
  Accuracy: mean_match=0.XX
```

### 6. Cleanup

Remove all temporary WAV files:

```bash
rm -f /tmp/roundtrip-bench-iter-*.wav
```

## Important notes

- ASR has a real GGUF inference path that activates when the manifest points to a valid GGUF file on disk. TTS currently uses deterministic fallback stubs.
- When no GGUF files are present, both sides use fallback paths. Timings reflect fallback overhead only -- do NOT present these as model performance benchmarks.
- State clearly in the report header whether each side used real inference or fallback, based on CLI stderr output.
- Per CLAUDE.md rules: never present fallback-path timings as real model benchmarks. Label the `Path:` field honestly.

## Timing methodology

Use nanosecond timestamps for accuracy:

```bash
START=$(date +%s%N)
./build/cli/qwen3-tts-cli ...
END=$(date +%s%N)
ELAPSED_MS=$(( (END - START) / 1000000 ))
```

This avoids parsing `time` output across different shells/locales.
