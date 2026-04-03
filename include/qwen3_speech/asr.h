#ifndef QWEN3_SPEECH_ASR_H
#define QWEN3_SPEECH_ASR_H

#include "status.h"
#include "audio_buffer.h"
#include "model_manifest.h"
#include "backend.h"
#include "stream.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Opaque handles ──────────────────────────────────────────────────────── */
typedef struct qwen3_speech_asr_model   *qwen3_speech_asr_model_t;
typedef struct qwen3_speech_asr_session *qwen3_speech_asr_session_t;
typedef struct qwen3_speech_asr_stream  *qwen3_speech_asr_stream_t;

/* ── Timestamp provenance ────────────────────────────────────────────────── */
typedef enum qwen3_speech_timestamp_source {
    QWEN3_SPEECH_TS_NONE            = 0,
    QWEN3_SPEECH_TS_DECODER_NATIVE  = 1,
    QWEN3_SPEECH_TS_FORCED_ALIGNER  = 2,
    QWEN3_SPEECH_TS_HEURISTIC       = 3,
} qwen3_speech_timestamp_source_t;

/* ── Result types ────────────────────────────────────────────────────────── */
typedef struct qwen3_speech_word_timing {
    const char *word;
    double start_sec;
    double end_sec;
    float confidence;
    qwen3_speech_timestamp_source_t source;
} qwen3_speech_word_timing_t;

typedef struct qwen3_speech_asr_result {
    uint32_t struct_size;
    const char *text;
    const char *language;
    const qwen3_speech_word_timing_t *word_timings;
    uint32_t word_timing_count;
    qwen3_speech_timestamp_source_t timestamp_source;
} qwen3_speech_asr_result_t;

static inline qwen3_speech_asr_result_t qwen3_speech_asr_result_default(void) {
    qwen3_speech_asr_result_t r;
    r.struct_size        = sizeof(r);
    r.text               = 0;
    r.language           = 0;
    r.word_timings       = 0;
    r.word_timing_count  = 0;
    r.timestamp_source   = QWEN3_SPEECH_TS_NONE;
    return r;
}

/* ── Params ──────────────────────────────────────────────────────────────── */
typedef struct qwen3_speech_asr_params {
    uint32_t struct_size;
    const char *language;        /* NULL = auto-detect */
    int32_t n_threads;
    int32_t beam_size;
    float temperature;
    int     detect_language;     /* 1 = detect only, 0 = transcribe */
} qwen3_speech_asr_params_t;

static inline qwen3_speech_asr_params_t qwen3_speech_asr_default_params(void) {
    qwen3_speech_asr_params_t p;
    p.struct_size      = sizeof(p);
    p.language         = 0;
    p.n_threads        = 0;
    p.beam_size        = 1;
    p.temperature      = 0.0f;
    p.detect_language  = 0;
    return p;
}

/* ── C API ───────────────────────────────────────────────────────────────── */
qwen3_speech_status_t qwen3_speech_asr_model_create(
    const char *manifest_path,
    qwen3_speech_asr_model_t *out_model);

qwen3_speech_status_t qwen3_speech_asr_model_create_with_backend_config(
    const char *manifest_path,
    const qwen3_speech_backend_config_t *backend_config,
    qwen3_speech_asr_model_t *out_model);

qwen3_speech_model_caps_t qwen3_speech_asr_model_capabilities(
    qwen3_speech_asr_model_t model);

void qwen3_speech_asr_model_destroy(qwen3_speech_asr_model_t model);

/* Offline transcription */
qwen3_speech_status_t qwen3_speech_asr_transcribe(
    qwen3_speech_asr_model_t model,
    const qwen3_speech_audio_buffer_t *audio,
    const qwen3_speech_asr_params_t *params,
    qwen3_speech_asr_result_t *out_result);

void qwen3_speech_asr_result_free(qwen3_speech_asr_result_t *result);

/* Streaming */
qwen3_speech_status_t qwen3_speech_asr_stream_create(
    qwen3_speech_asr_model_t model,
    const qwen3_speech_asr_params_t *params,
    qwen3_speech_asr_stream_t *out_stream);

qwen3_speech_status_t qwen3_speech_asr_stream_push_audio(
    qwen3_speech_asr_stream_t stream,
    const float *samples,
    uint32_t sample_count);

qwen3_speech_status_t qwen3_speech_asr_stream_flush(
    qwen3_speech_asr_stream_t stream);

qwen3_speech_status_t qwen3_speech_asr_stream_pull_event(
    qwen3_speech_asr_stream_t stream,
    qwen3_speech_event_t *out_event);

qwen3_speech_status_t qwen3_speech_asr_stream_cancel(
    qwen3_speech_asr_stream_t stream);

void qwen3_speech_asr_stream_destroy(qwen3_speech_asr_stream_t stream);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#include <memory>
#include <string>
#include <vector>

namespace qwen3_speech {

struct WordTiming {
    std::string word;
    double start_sec = 0.0;
    double end_sec = 0.0;
    float confidence = 0.0f;
    qwen3_speech_timestamp_source_t source = QWEN3_SPEECH_TS_NONE;
};

struct ASRResult {
    std::string text;
    std::string language;
    std::vector<WordTiming> word_timings;
    qwen3_speech_timestamp_source_t timestamp_source = QWEN3_SPEECH_TS_NONE;
};

struct ASRParams {
    std::string language;
    int32_t n_threads = 0;
    int32_t beam_size = 1;
    float temperature = 0.0f;
    bool detect_language = false;
};

class ASRModel {
public:
    virtual ~ASRModel() = default;

    virtual const ModelManifest &manifest() const = 0;
    virtual qwen3_speech_model_caps_t capabilities() const = 0;

    virtual Result<ASRResult> transcribe(const AudioBuffer &audio,
                                          const ASRParams &params) = 0;
};

class ASRStreamSession {
public:
    virtual ~ASRStreamSession() = default;

    virtual Status start(const ASRParams &params) = 0;
    virtual Status push_audio(const float *samples, size_t count) = 0;
    virtual Status flush() = 0;
    virtual Result<qwen3_speech_event_t> pull_event() = 0;
    virtual Status cancel() = 0;
};

} // namespace qwen3_speech
#endif

#endif /* QWEN3_SPEECH_ASR_H */
