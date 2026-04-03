#ifndef QWEN3_SPEECH_TTS_H
#define QWEN3_SPEECH_TTS_H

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
typedef struct qwen3_speech_tts_model    *qwen3_speech_tts_model_t;
typedef struct qwen3_speech_tts_session  *qwen3_speech_tts_session_t;
typedef struct qwen3_speech_tts_stream   *qwen3_speech_tts_stream_t;
typedef struct qwen3_speech_speaker_embed *qwen3_speech_speaker_embed_t;

/* ── Params ──────────────────────────────────────────────────────────────── */
typedef struct qwen3_speech_tts_params {
    uint32_t struct_size;
    const char *language;         /* BCP-47, e.g. "zh", "en" */
    float temperature;
    float top_p;
    int32_t top_k;
    int32_t max_new_tokens;
    int32_t seed;
    int32_t n_threads;
    /* Speaker conditioning (NULL = default voice) */
    qwen3_speech_speaker_embed_t speaker;
    /* Instruction / voice-design prompt (NULL = none) */
    const char *instruction;
} qwen3_speech_tts_params_t;

static inline qwen3_speech_tts_params_t qwen3_speech_tts_default_params(void) {
    qwen3_speech_tts_params_t p;
    p.struct_size    = sizeof(p);
    p.language       = "zh";
    p.temperature    = 0.6f;
    p.top_p          = 0.9f;
    p.top_k          = 50;
    p.max_new_tokens = 2048;
    p.seed           = -1;
    p.n_threads      = 0;
    p.speaker        = 0;
    p.instruction    = 0;
    return p;
}

/* ── C API ───────────────────────────────────────────────────────────────── */
qwen3_speech_status_t qwen3_speech_tts_model_create(
    const char *manifest_path,
    qwen3_speech_tts_model_t *out_model);

qwen3_speech_status_t qwen3_speech_tts_model_create_with_backend_config(
    const char *manifest_path,
    const qwen3_speech_backend_config_t *backend_config,
    qwen3_speech_tts_model_t *out_model);

qwen3_speech_model_caps_t qwen3_speech_tts_model_capabilities(
    qwen3_speech_tts_model_t model);

void qwen3_speech_tts_model_destroy(qwen3_speech_tts_model_t model);

/* Offline synthesis */
qwen3_speech_status_t qwen3_speech_tts_synthesize(
    qwen3_speech_tts_model_t model,
    const char *text,
    const qwen3_speech_tts_params_t *params,
    qwen3_speech_audio_buffer_t *out_audio);

/* Speaker embedding */
qwen3_speech_status_t qwen3_speech_speaker_embed_create(
    qwen3_speech_tts_model_t model,
    const qwen3_speech_audio_buffer_t *reference_audio,
    qwen3_speech_speaker_embed_t *out_embed);

void qwen3_speech_speaker_embed_destroy(qwen3_speech_speaker_embed_t embed);

/* Streaming */
qwen3_speech_status_t qwen3_speech_tts_stream_create(
    qwen3_speech_tts_model_t model,
    const char *text,
    const qwen3_speech_tts_params_t *params,
    qwen3_speech_tts_stream_t *out_stream);

qwen3_speech_status_t qwen3_speech_tts_stream_pull_event(
    qwen3_speech_tts_stream_t stream,
    qwen3_speech_event_t *out_event);

qwen3_speech_status_t qwen3_speech_tts_stream_cancel(
    qwen3_speech_tts_stream_t stream);

void qwen3_speech_tts_stream_destroy(qwen3_speech_tts_stream_t stream);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#include <memory>
#include <functional>

namespace qwen3_speech {

class SpeakerEmbedding {
public:
    SpeakerEmbedding() = default;
    explicit SpeakerEmbedding(std::vector<float> data) : data_(std::move(data)) {}

    const float *data() const { return data_.data(); }
    size_t dim() const { return data_.size(); }
    bool empty() const { return data_.empty(); }

    Status save(const std::string &path) const;
    static Result<SpeakerEmbedding> load(const std::string &path);

private:
    std::vector<float> data_;
};

struct TTSParams {
    std::string language = "zh";
    float temperature = 0.6f;
    float top_p = 0.9f;
    int32_t top_k = 50;
    int32_t max_new_tokens = 2048;
    int32_t seed = -1;
    int32_t n_threads = 0;
    std::shared_ptr<SpeakerEmbedding> speaker;
    std::string instruction;
};

class TTSModel {
public:
    virtual ~TTSModel() = default;

    virtual const ModelManifest &manifest() const = 0;
    virtual qwen3_speech_model_caps_t capabilities() const = 0;

    virtual Result<AudioBuffer> synthesize(const std::string &text,
                                            const TTSParams &params) = 0;
    virtual Result<SpeakerEmbedding> extract_speaker(const AudioBuffer &audio) = 0;
};

class TTSStreamSession {
public:
    virtual ~TTSStreamSession() = default;

    virtual Status start(const std::string &text, const TTSParams &params) = 0;
    virtual Result<qwen3_speech_event_t> pull_event() = 0;
    virtual Status cancel() = 0;
};

} // namespace qwen3_speech
#endif

#endif /* QWEN3_SPEECH_TTS_H */
