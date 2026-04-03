#include "qwen3_speech/asr.h"
#include "qwen3_speech/status.h"
#include "backend_config_util.h"
#include "runtime/ggml/ggml_backend.h"
#include "asr/asr_pipeline.h"
#include "asr/asr_stream_session.h"
#include "asr/ref_impl/stream_session.h"

#include <memory>
#include <cstring>
#include <mutex>
#include <vector>

using namespace qwen3_speech;

/* ── Internal handle structs ─────────────────────────────────────────────── */

struct qwen3_speech_asr_model {
    std::unique_ptr<ASRModel> impl;
};

struct qwen3_speech_asr_stream {
    std::unique_ptr<ASRStreamSession> impl;
};

/* Storage for C result strings that must outlive the call */
struct ASRResultStorage {
    std::string text;
    std::string language;
    std::vector<std::string> words;
    std::vector<qwen3_speech_word_timing_t> c_timings;
};

static thread_local std::unique_ptr<ASRResultStorage> g_asr_result;
static thread_local std::string asr_last_error;

static qwen3_speech_status_t set_error(const Status &s) {
    asr_last_error = s.message();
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

extern "C" qwen3_speech_status_t qwen3_speech_asr_model_create(
    const char *manifest_path,
    qwen3_speech_asr_model_t *out_model)
{
    return qwen3_speech_asr_model_create_with_backend_config(
        manifest_path, nullptr, out_model);
}

extern "C" qwen3_speech_status_t qwen3_speech_asr_model_create_with_backend_config(
    const char *manifest_path,
    const qwen3_speech_backend_config_t *backend_config_c,
    qwen3_speech_asr_model_t *out_model)
{
    if (!manifest_path || !out_model) {
        return QWEN3_SPEECH_STATUS_INVALID_ARGUMENT;
    }

    *out_model = nullptr;

    auto backend_status = ensure_backends_registered();
    if (!backend_status.is_ok()) {
        return set_error(backend_status);
    }

    auto pipeline = std::make_unique<ASRPipelineModel>();
    BackendConfig backend_config;
    auto config_status = build_backend_config(backend_config_c, backend_config);
    if (!config_status.is_ok()) {
        return set_error(config_status);
    }
    auto load_status = pipeline->load(manifest_path, backend_config);
    if (!load_status.is_ok()) {
        return set_error(load_status);
    }

    auto *handle = new qwen3_speech_asr_model();
    handle->impl = std::move(pipeline);
    *out_model = handle;
    return QWEN3_SPEECH_STATUS_OK;
}

extern "C" qwen3_speech_model_caps_t qwen3_speech_asr_model_capabilities(
    qwen3_speech_asr_model_t model)
{
    if (!model || !model->impl) return 0;
    return model->impl->capabilities();
}

extern "C" void qwen3_speech_asr_model_destroy(qwen3_speech_asr_model_t model) {
    delete model;
}

/* ── Offline transcription ───────────────────────────────────────────────── */

extern "C" qwen3_speech_status_t qwen3_speech_asr_transcribe(
    qwen3_speech_asr_model_t model,
    const qwen3_speech_audio_buffer_t *audio,
    const qwen3_speech_asr_params_t *params,
    qwen3_speech_asr_result_t *out_result)
{
    if (!model || !model->impl || !audio || !out_result) {
        return QWEN3_SPEECH_STATUS_INVALID_ARGUMENT;
    }

    AudioBuffer audio_buf(
        std::vector<float>(audio->data, audio->data + audio->sample_count),
        audio->sample_rate,
        audio->channels);

    ASRParams cpp_params;
    if (params) {
        if (params->language) cpp_params.language = params->language;
        cpp_params.n_threads       = params->n_threads;
        cpp_params.beam_size       = params->beam_size;
        cpp_params.temperature     = params->temperature;
        cpp_params.detect_language = (params->detect_language != 0);
    }

    auto result = model->impl->transcribe(audio_buf, cpp_params);
    if (!result.is_ok()) {
        return set_error(result.status());
    }

    auto &asr = result.value();
    g_asr_result = std::make_unique<ASRResultStorage>();
    g_asr_result->text = std::move(asr.text);
    g_asr_result->language = std::move(asr.language);

    g_asr_result->c_timings.resize(asr.word_timings.size());
    g_asr_result->words.resize(asr.word_timings.size());
    for (size_t i = 0; i < asr.word_timings.size(); ++i) {
        g_asr_result->words[i] = std::move(asr.word_timings[i].word);
        auto &ct = g_asr_result->c_timings[i];
        ct.word       = g_asr_result->words[i].c_str();
        ct.start_sec  = asr.word_timings[i].start_sec;
        ct.end_sec    = asr.word_timings[i].end_sec;
        ct.confidence = asr.word_timings[i].confidence;
        ct.source     = asr.word_timings[i].source;
    }

    *out_result = qwen3_speech_asr_result_default();
    out_result->text              = g_asr_result->text.c_str();
    out_result->language          = g_asr_result->language.c_str();
    out_result->word_timings      = g_asr_result->c_timings.data();
    out_result->word_timing_count = static_cast<uint32_t>(g_asr_result->c_timings.size());
    out_result->timestamp_source  = asr.timestamp_source;
    return QWEN3_SPEECH_STATUS_OK;
}

extern "C" void qwen3_speech_asr_result_free(qwen3_speech_asr_result_t *result) {
    if (result) {
        g_asr_result.reset();
        *result = qwen3_speech_asr_result_default();
    }
}

/* ── Streaming ASR ───────────────────────────────────────────────────────── */

extern "C" qwen3_speech_status_t qwen3_speech_asr_stream_create(
    qwen3_speech_asr_model_t model,
    const qwen3_speech_asr_params_t *params,
    qwen3_speech_asr_stream_t *out_stream)
{
    if (!model || !out_stream) {
        return QWEN3_SPEECH_STATUS_INVALID_ARGUMENT;
    }
    *out_stream = nullptr;
    if ((model->impl->capabilities() & QWEN3_SPEECH_CAP_STREAMING_ASR) == 0) {
        return set_error(Status(QWEN3_SPEECH_STATUS_CAPABILITY_MISSING,
                                "asr streaming is not supported by this model"));
    }

    auto *pipeline = dynamic_cast<ASRPipelineModel *>(model->impl.get());
    if (!pipeline) {
        return set_error(Status(QWEN3_SPEECH_STATUS_ERROR,
                                "asr model does not expose a concrete pipeline"));
    }

    ASRParams cpp_params;
    if (params) {
        if (params->language) cpp_params.language = params->language;
        cpp_params.n_threads = params->n_threads;
        cpp_params.beam_size = params->beam_size;
        cpp_params.temperature = params->temperature;
        cpp_params.detect_language = (params->detect_language != 0);
    }

    std::unique_ptr<ASRStreamSession> stream;
    if (pipeline->uses_reference_asr()) {
        stream = std::make_unique<ReferenceAsrStreamSession>(*pipeline);
    } else {
        stream = std::make_unique<ASRStreamSessionImpl>(*pipeline);
    }
    auto start_status = stream->start(cpp_params);
    if (!start_status.is_ok()) {
        return set_error(start_status);
    }

    auto *handle = new qwen3_speech_asr_stream();
    handle->impl = std::move(stream);
    *out_stream = handle;
    return QWEN3_SPEECH_STATUS_OK;
}

extern "C" qwen3_speech_status_t qwen3_speech_asr_stream_push_audio(
    qwen3_speech_asr_stream_t stream,
    const float *samples,
    uint32_t sample_count)
{
    if (!stream || !stream->impl || !samples) {
        return QWEN3_SPEECH_STATUS_INVALID_ARGUMENT;
    }
    auto s = stream->impl->push_audio(samples, sample_count);
    return s.is_ok() ? QWEN3_SPEECH_STATUS_OK : set_error(s);
}

extern "C" qwen3_speech_status_t qwen3_speech_asr_stream_flush(
    qwen3_speech_asr_stream_t stream)
{
    if (!stream || !stream->impl) {
        return QWEN3_SPEECH_STATUS_INVALID_ARGUMENT;
    }
    auto s = stream->impl->flush();
    return s.is_ok() ? QWEN3_SPEECH_STATUS_OK : set_error(s);
}

extern "C" qwen3_speech_status_t qwen3_speech_asr_stream_pull_event(
    qwen3_speech_asr_stream_t stream,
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

extern "C" qwen3_speech_status_t qwen3_speech_asr_stream_cancel(
    qwen3_speech_asr_stream_t stream)
{
    if (!stream || !stream->impl) {
        return QWEN3_SPEECH_STATUS_INVALID_ARGUMENT;
    }
    auto s = stream->impl->cancel();
    return s.is_ok() ? QWEN3_SPEECH_STATUS_OK : set_error(s);
}

extern "C" void qwen3_speech_asr_stream_destroy(
    qwen3_speech_asr_stream_t stream)
{
    delete stream;
}
