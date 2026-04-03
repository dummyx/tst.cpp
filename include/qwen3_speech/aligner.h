#ifndef QWEN3_SPEECH_ALIGNER_H
#define QWEN3_SPEECH_ALIGNER_H

#include "status.h"
#include "audio_buffer.h"
#include "asr.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qwen3_speech_aligner_model *qwen3_speech_aligner_model_t;

typedef struct qwen3_speech_aligner_params {
    uint32_t struct_size;
    const char *language;
    int32_t n_threads;
} qwen3_speech_aligner_params_t;

static inline qwen3_speech_aligner_params_t
qwen3_speech_aligner_default_params(void) {
    qwen3_speech_aligner_params_t p;
    p.struct_size = sizeof(p);
    p.language    = 0;
    p.n_threads   = 0;
    return p;
}

typedef struct qwen3_speech_alignment_result {
    uint32_t struct_size;
    const qwen3_speech_word_timing_t *word_timings;
    uint32_t word_timing_count;
} qwen3_speech_alignment_result_t;

qwen3_speech_status_t qwen3_speech_aligner_model_create(
    const char *manifest_path,
    qwen3_speech_aligner_model_t *out_model);

qwen3_speech_status_t qwen3_speech_aligner_model_create_with_backend_config(
    const char *manifest_path,
    const qwen3_speech_backend_config_t *backend_config,
    qwen3_speech_aligner_model_t *out_model);

void qwen3_speech_aligner_model_destroy(
    qwen3_speech_aligner_model_t model);

qwen3_speech_status_t qwen3_speech_aligner_align(
    qwen3_speech_aligner_model_t model,
    const qwen3_speech_audio_buffer_t *audio,
    const char *text,
    const qwen3_speech_aligner_params_t *params,
    qwen3_speech_alignment_result_t *out_result);

void qwen3_speech_alignment_result_free(
    qwen3_speech_alignment_result_t *result);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#include <memory>
#include <string>
#include <vector>

namespace qwen3_speech {

struct AlignmentResult {
    std::vector<WordTiming> word_timings;
};

struct AlignerParams {
    std::string language;
    int32_t n_threads = 0;
};

class AlignerModel {
public:
    virtual ~AlignerModel() = default;

    virtual const ModelManifest &manifest() const = 0;

    virtual Result<AlignmentResult> align(const AudioBuffer &audio,
                                           const std::string &text,
                                           const AlignerParams &params) = 0;
};

} // namespace qwen3_speech
#endif

#endif /* QWEN3_SPEECH_ALIGNER_H */
