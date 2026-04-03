#ifndef QWEN3_SPEECH_TTS_TRANSFORMER_H
#define QWEN3_SPEECH_TTS_TRANSFORMER_H

#include "qwen3_speech/status.h"
#include "qwen3_speech/model_manifest.h"
#include "qwen3_speech/backend.h"
#include "qwen3_speech/tts.h"

#include <cstdint>
#include <vector>

namespace qwen3_speech {

/// Parameters controlling transformer speech-code generation.
struct TransformerGenerateParams {
    float temperature = 0.6f;
    float top_p = 0.9f;
    int32_t top_k = 50;
    int32_t max_new_tokens = 2048;
    int32_t seed = -1;
    int32_t n_threads = 0;
};

struct TransformerStreamState {
    uint64_t rng_state = 0;
    int32_t total_codes = 0;
    int32_t produced_codes = 0;
};

/// TTSTransformer represents the Qwen3 speech code generation transformer.
/// It takes token prompts (with optional speaker conditioning) and produces
/// a sequence of discrete speech codes.
class TTSTransformer {
public:
    TTSTransformer() = default;
    ~TTSTransformer() = default;

    // Non-copyable, movable.
    TTSTransformer(const TTSTransformer &) = delete;
    TTSTransformer &operator=(const TTSTransformer &) = delete;
    TTSTransformer(TTSTransformer &&) = default;
    TTSTransformer &operator=(TTSTransformer &&) = default;

    /// Load transformer weights from the manifest / backend.
    Status load(const ModelManifest &manifest, BackendContext *backend);

    /// Generate speech codes from a token prompt and optional speaker embedding.
    /// Returns a vector of discrete speech codes.
    Result<std::vector<int32_t>> generate(
        const std::vector<int32_t> &prompt_tokens,
        const SpeakerEmbedding *speaker_embed,
        const TransformerGenerateParams &params);

    Status start_stream(
        const std::vector<int32_t> &prompt_tokens,
        const SpeakerEmbedding *speaker_embed,
        const TransformerGenerateParams &params,
        TransformerStreamState *out_state) const;

    Result<std::vector<int32_t>> generate_next_chunk(
        TransformerStreamState &state,
        int32_t max_codes) const;

    bool is_loaded() const { return loaded_; }
    int32_t codes_per_frame() const { return codes_per_frame_; }

private:
    bool loaded_ = false;
    BackendContext *backend_ = nullptr;
    int32_t codebook_size_ = 1024;
    int32_t codes_per_frame_ = 8;
    int32_t default_frame_count_ = 96;
};

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_TTS_TRANSFORMER_H
