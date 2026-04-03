#include "qwen3_speech/tts.h"
#include "qwen3_speech/status.h"
#include "backend_config_util.h"
#include "runtime/ggml/ggml_backend.h"
#include "tts/tts_pipeline.h"
#include "tts/tts_stream_session.h"

#include <memory>
#include <cstring>
#include <mutex>

using namespace qwen3_speech;

/* ── Internal handle structs ─────────────────────────────────────────────── */

struct qwen3_speech_tts_model {
    std::unique_ptr<TTSModel> impl;
    AudioBuffer last_audio;
};

struct qwen3_speech_tts_stream {
    std::unique_ptr<TTSStreamSession> impl;
};

struct qwen3_speech_speaker_embed {
    SpeakerEmbedding embed;
};

/* ── Thread-local error ──────────────────────────────────────────────────── */

static thread_local std::string tts_last_error;

static qwen3_speech_status_t set_error(const Status &s) {
    tts_last_error = s.message();
    return s.code();
}

static Status ensure_backends_registered() {
#if defined(QWEN3_SPEECH_GGML)
    static std::mutex init_mutex;
    static Status init_status = Status::ok();
    static bool init_done = false;
    std::lock_guard<std::mutex> lock(init_mutex);
    if (!init_done) {
        init_status = register_compiled_ggml_backends();
        if (init_status.is_ok()) {
            init_done = true;
        }
    }
    return init_status;
#else
    return Status(QWEN3_SPEECH_STATUS_NOT_SUPPORTED,
                  "no runtime backend compiled in");
#endif
}

/* ── Model lifecycle ─────────────────────────────────────────────────────── */

extern "C" qwen3_speech_status_t qwen3_speech_tts_model_create(
    const char *manifest_path,
    qwen3_speech_tts_model_t *out_model)
{
    return qwen3_speech_tts_model_create_with_backend_config(
        manifest_path, nullptr, out_model);
}

extern "C" qwen3_speech_status_t qwen3_speech_tts_model_create_with_backend_config(
    const char *manifest_path,
    const qwen3_speech_backend_config_t *backend_config_c,
    qwen3_speech_tts_model_t *out_model)
{
    if (!manifest_path || !out_model) {
        return QWEN3_SPEECH_STATUS_INVALID_ARGUMENT;
    }

    *out_model = nullptr;

    auto backend_status = ensure_backends_registered();
    if (!backend_status.is_ok()) {
        return set_error(backend_status);
    }

    auto pipeline = std::make_unique<TTSPipelineModel>();
    BackendConfig backend_config;
    auto config_status = build_backend_config(backend_config_c, backend_config);
    if (!config_status.is_ok()) {
        return set_error(config_status);
    }
    auto load_status = pipeline->load(manifest_path, backend_config);
    if (!load_status.is_ok()) {
        return set_error(load_status);
    }

    auto *handle = new qwen3_speech_tts_model();
    handle->impl = std::move(pipeline);
    *out_model = handle;
    return QWEN3_SPEECH_STATUS_OK;
}

extern "C" qwen3_speech_model_caps_t qwen3_speech_tts_model_capabilities(
    qwen3_speech_tts_model_t model)
{
    if (!model || !model->impl) return 0;
    return model->impl->capabilities();
}

extern "C" void qwen3_speech_tts_model_destroy(qwen3_speech_tts_model_t model) {
    delete model;
}

/* ── Offline synthesis ───────────────────────────────────────────────────── */

extern "C" qwen3_speech_status_t qwen3_speech_tts_synthesize(
    qwen3_speech_tts_model_t model,
    const char *text,
    const qwen3_speech_tts_params_t *params,
    qwen3_speech_audio_buffer_t *out_audio)
{
    if (!model || !model->impl || !text || !out_audio) {
        return QWEN3_SPEECH_STATUS_INVALID_ARGUMENT;
    }

    TTSParams cpp_params;
    if (params) {
        if (params->language) cpp_params.language = params->language;
        cpp_params.temperature    = params->temperature;
        cpp_params.top_p          = params->top_p;
        cpp_params.top_k          = params->top_k;
        cpp_params.max_new_tokens = params->max_new_tokens;
        cpp_params.seed           = params->seed;
        cpp_params.n_threads      = params->n_threads;
        if (params->instruction) cpp_params.instruction = params->instruction;
        if (params->speaker) {
            cpp_params.speaker = std::make_shared<SpeakerEmbedding>(
                params->speaker->embed);
        }
    }

    auto result = model->impl->synthesize(text, cpp_params);
    if (!result.is_ok()) {
        return set_error(result.status());
    }

    model->last_audio = result.take_value();
    out_audio->data         = model->last_audio.data();
    out_audio->sample_count = model->last_audio.sample_count();
    out_audio->sample_rate  = model->last_audio.sample_rate();
    out_audio->channels     = model->last_audio.channels();
    return QWEN3_SPEECH_STATUS_OK;
}

/* ── Speaker embedding ───────────────────────────────────────────────────── */

extern "C" qwen3_speech_status_t qwen3_speech_speaker_embed_create(
    qwen3_speech_tts_model_t model,
    const qwen3_speech_audio_buffer_t *reference_audio,
    qwen3_speech_speaker_embed_t *out_embed)
{
    if (!model || !model->impl || !reference_audio || !out_embed) {
        return QWEN3_SPEECH_STATUS_INVALID_ARGUMENT;
    }

    AudioBuffer audio(
        std::vector<float>(reference_audio->data,
                           reference_audio->data + reference_audio->sample_count),
        reference_audio->sample_rate,
        reference_audio->channels);

    auto result = model->impl->extract_speaker(audio);
    if (!result.is_ok()) {
        return set_error(result.status());
    }

    auto *handle = new qwen3_speech_speaker_embed();
    handle->embed = result.take_value();
    *out_embed = handle;
    return QWEN3_SPEECH_STATUS_OK;
}

extern "C" void qwen3_speech_speaker_embed_destroy(
    qwen3_speech_speaker_embed_t embed)
{
    delete embed;
}

/* ── Streaming TTS ───────────────────────────────────────────────────────── */

extern "C" qwen3_speech_status_t qwen3_speech_tts_stream_create(
    qwen3_speech_tts_model_t model,
    const char *text,
    const qwen3_speech_tts_params_t *params,
    qwen3_speech_tts_stream_t *out_stream)
{
    if (!model || !text || !out_stream) {
        return QWEN3_SPEECH_STATUS_INVALID_ARGUMENT;
    }

    *out_stream = nullptr;
    if ((model->impl->capabilities() & QWEN3_SPEECH_CAP_STREAMING_TTS) == 0) {
        return set_error(Status(QWEN3_SPEECH_STATUS_CAPABILITY_MISSING,
                                "tts streaming is not supported by this model"));
    }

    auto *pipeline = dynamic_cast<TTSPipelineModel *>(model->impl.get());
    if (!pipeline) {
        return set_error(Status(QWEN3_SPEECH_STATUS_ERROR,
                                "tts model does not expose a concrete pipeline"));
    }

    TTSParams cpp_params;
    if (params) {
        if (params->language) cpp_params.language = params->language;
        cpp_params.temperature = params->temperature;
        cpp_params.top_p = params->top_p;
        cpp_params.top_k = params->top_k;
        cpp_params.max_new_tokens = params->max_new_tokens;
        cpp_params.seed = params->seed;
        cpp_params.n_threads = params->n_threads;
        if (params->instruction) cpp_params.instruction = params->instruction;
        if (params->speaker) {
            cpp_params.speaker = std::make_shared<SpeakerEmbedding>(params->speaker->embed);
        }
    }

    auto stream = std::make_unique<TTSStreamSessionImpl>(*pipeline);
    auto start_status = stream->start(text, cpp_params);
    if (!start_status.is_ok()) {
        return set_error(start_status);
    }

    auto *handle = new qwen3_speech_tts_stream();
    handle->impl = std::move(stream);
    *out_stream = handle;
    return QWEN3_SPEECH_STATUS_OK;
}

extern "C" qwen3_speech_status_t qwen3_speech_tts_stream_pull_event(
    qwen3_speech_tts_stream_t stream,
    qwen3_speech_event_t *out_event)
{
    if (!stream || !stream->impl || !out_event) {
        return QWEN3_SPEECH_STATUS_INVALID_ARGUMENT;
    }

    auto result = stream->impl->pull_event();
    if (!result.is_ok()) {
        return set_error(result.status());
    }
    *out_event = result.value();
    return QWEN3_SPEECH_STATUS_OK;
}

extern "C" qwen3_speech_status_t qwen3_speech_tts_stream_cancel(
    qwen3_speech_tts_stream_t stream)
{
    if (!stream || !stream->impl) {
        return QWEN3_SPEECH_STATUS_INVALID_ARGUMENT;
    }
    auto s = stream->impl->cancel();
    return s.is_ok() ? QWEN3_SPEECH_STATUS_OK : set_error(s);
}

extern "C" void qwen3_speech_tts_stream_destroy(
    qwen3_speech_tts_stream_t stream)
{
    delete stream;
}
