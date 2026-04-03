#include "qwen3_speech/aligner.h"
#include "qwen3_speech/status.h"
#include "backend_config_util.h"
#include "runtime/ggml/ggml_backend.h"
#include "asr/forced_aligner.h"

#include <memory>
#include <cstring>
#include <mutex>
#include <vector>

using namespace qwen3_speech;

/* ── Internal handle struct ──────────────────────────────────────────────── */

struct qwen3_speech_aligner_model {
    std::unique_ptr<AlignerModel> impl;
};

/* Storage for C result strings */
struct AlignResultStorage {
    std::vector<std::string> words;
    std::vector<qwen3_speech_word_timing_t> c_timings;
};

static thread_local std::unique_ptr<AlignResultStorage> g_align_result;
static thread_local std::string aligner_last_error;

static qwen3_speech_status_t set_error(const Status &s) {
    aligner_last_error = s.message();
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

extern "C" qwen3_speech_status_t qwen3_speech_aligner_model_create(
    const char *manifest_path,
    qwen3_speech_aligner_model_t *out_model)
{
    return qwen3_speech_aligner_model_create_with_backend_config(
        manifest_path, nullptr, out_model);
}

extern "C" qwen3_speech_status_t qwen3_speech_aligner_model_create_with_backend_config(
    const char *manifest_path,
    const qwen3_speech_backend_config_t *backend_config_c,
    qwen3_speech_aligner_model_t *out_model)
{
    if (!manifest_path || !out_model) {
        return QWEN3_SPEECH_STATUS_INVALID_ARGUMENT;
    }
    *out_model = nullptr;

    auto backend_status = ensure_backends_registered();
    if (!backend_status.is_ok()) {
        return set_error(backend_status);
    }

    auto aligner = std::make_unique<ForcedAlignerModel>();
    BackendConfig backend_config;
    auto config_status = build_backend_config(backend_config_c, backend_config);
    if (!config_status.is_ok()) {
        return set_error(config_status);
    }
    auto load_status = aligner->load(manifest_path, backend_config);
    if (!load_status.is_ok()) {
        return set_error(load_status);
    }

    auto *handle = new qwen3_speech_aligner_model();
    handle->impl = std::move(aligner);
    *out_model = handle;
    return QWEN3_SPEECH_STATUS_OK;
}

extern "C" void qwen3_speech_aligner_model_destroy(
    qwen3_speech_aligner_model_t model)
{
    delete model;
}

/* ── Alignment ───────────────────────────────────────────────────────────── */

extern "C" qwen3_speech_status_t qwen3_speech_aligner_align(
    qwen3_speech_aligner_model_t model,
    const qwen3_speech_audio_buffer_t *audio,
    const char *text,
    const qwen3_speech_aligner_params_t *params,
    qwen3_speech_alignment_result_t *out_result)
{
    if (!model || !model->impl || !audio || !text || !out_result) {
        return QWEN3_SPEECH_STATUS_INVALID_ARGUMENT;
    }

    AudioBuffer audio_buf(
        std::vector<float>(audio->data, audio->data + audio->sample_count),
        audio->sample_rate,
        audio->channels);

    AlignerParams cpp_params;
    if (params) {
        if (params->language) cpp_params.language = params->language;
        cpp_params.n_threads = params->n_threads;
    }

    auto result = model->impl->align(audio_buf, text, cpp_params);
    if (!result.is_ok()) {
        return set_error(result.status());
    }

    auto &ar = result.value();
    g_align_result = std::make_unique<AlignResultStorage>();
    g_align_result->c_timings.resize(ar.word_timings.size());
    g_align_result->words.resize(ar.word_timings.size());
    for (size_t i = 0; i < ar.word_timings.size(); ++i) {
        g_align_result->words[i] = std::move(ar.word_timings[i].word);
        auto &ct = g_align_result->c_timings[i];
        ct.word       = g_align_result->words[i].c_str();
        ct.start_sec  = ar.word_timings[i].start_sec;
        ct.end_sec    = ar.word_timings[i].end_sec;
        ct.confidence = ar.word_timings[i].confidence;
        ct.source     = ar.word_timings[i].source;
    }

    out_result->struct_size       = sizeof(qwen3_speech_alignment_result_t);
    out_result->word_timings      = g_align_result->c_timings.data();
    out_result->word_timing_count = static_cast<uint32_t>(g_align_result->c_timings.size());
    return QWEN3_SPEECH_STATUS_OK;
}

extern "C" void qwen3_speech_alignment_result_free(
    qwen3_speech_alignment_result_t *result)
{
    if (result) {
        g_align_result.reset();
        result->word_timings      = nullptr;
        result->word_timing_count = 0;
    }
}
