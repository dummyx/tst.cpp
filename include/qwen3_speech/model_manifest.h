#ifndef QWEN3_SPEECH_MODEL_MANIFEST_H
#define QWEN3_SPEECH_MODEL_MANIFEST_H

#include "status.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum qwen3_speech_model_type {
    QWEN3_SPEECH_MODEL_TTS         = 0,
    QWEN3_SPEECH_MODEL_ASR         = 1,
    QWEN3_SPEECH_MODEL_ALIGNER     = 2,
    QWEN3_SPEECH_MODEL_AUDIO_TOKENIZER = 3,
} qwen3_speech_model_type_t;

typedef enum qwen3_speech_precision {
    QWEN3_SPEECH_PRECISION_F32  = 0,
    QWEN3_SPEECH_PRECISION_F16  = 1,
    QWEN3_SPEECH_PRECISION_Q8_0 = 2,
    QWEN3_SPEECH_PRECISION_Q4_0 = 3,
    QWEN3_SPEECH_PRECISION_Q4_1 = 4,
} qwen3_speech_precision_t;

/* Model capability flags */
typedef uint64_t qwen3_speech_model_caps_t;

#define QWEN3_SPEECH_CAP_VOICE_CLONE              (1ULL << 0)
#define QWEN3_SPEECH_CAP_SPEAKER_EMBED_EXTRACT    (1ULL << 1)
#define QWEN3_SPEECH_CAP_SPEAKER_EMBED_REUSE      (1ULL << 2)
#define QWEN3_SPEECH_CAP_VOICE_DESIGN             (1ULL << 3)
#define QWEN3_SPEECH_CAP_CUSTOM_VOICE             (1ULL << 4)
#define QWEN3_SPEECH_CAP_INSTRUCTION_CONTROL      (1ULL << 5)
#define QWEN3_SPEECH_CAP_STREAMING_TTS            (1ULL << 6)
#define QWEN3_SPEECH_CAP_AUDIO_TOKENIZER_ENCODE   (1ULL << 7)
#define QWEN3_SPEECH_CAP_AUDIO_TOKENIZER_DECODE   (1ULL << 8)
#define QWEN3_SPEECH_CAP_LANGUAGE_DETECTION       (1ULL << 9)
#define QWEN3_SPEECH_CAP_TIMESTAMPS               (1ULL << 10)
#define QWEN3_SPEECH_CAP_FORCED_ALIGNMENT         (1ULL << 11)
#define QWEN3_SPEECH_CAP_STREAMING_ASR            (1ULL << 12)
#define QWEN3_SPEECH_CAP_BATCH_INFERENCE          (1ULL << 13)

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#include <string>
#include <vector>
#include <unordered_map>

namespace qwen3_speech {

struct ModelArtifact {
    std::string logical_name;
    std::string filename;
    std::string format;       // "gguf", "coreml", "onnx", etc.
    std::string backend_hint; // which backend needs this
};

struct ModelManifest {
    std::string model_id;
    qwen3_speech_model_type_t model_type = QWEN3_SPEECH_MODEL_TTS;
    std::string variant;
    qwen3_speech_precision_t precision = QWEN3_SPEECH_PRECISION_F16;
    int32_t sample_rate = 24000;
    qwen3_speech_model_caps_t capabilities = 0;
    uint32_t tensor_naming_version = 1;
    std::string conversion_tool;
    std::string conversion_commit;

    std::vector<ModelArtifact> artifacts;
    std::unordered_map<std::string, std::string> metadata;

    bool has_capability(qwen3_speech_model_caps_t cap) const {
        return (capabilities & cap) != 0;
    }

    static Result<ModelManifest> load_from_file(const std::string &path);
    static Result<ModelManifest> load_from_json(const std::string &json);
    Status save_to_file(const std::string &path) const;
};

} // namespace qwen3_speech
#endif

#endif /* QWEN3_SPEECH_MODEL_MANIFEST_H */
