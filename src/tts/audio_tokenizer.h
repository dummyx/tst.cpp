#ifndef QWEN3_SPEECH_TTS_AUDIO_TOKENIZER_IMPL_H
#define QWEN3_SPEECH_TTS_AUDIO_TOKENIZER_IMPL_H

#include "qwen3_speech/tokenizer.h"
#include "qwen3_speech/model_manifest.h"
#include "qwen3_speech/backend.h"

#include <cstdint>
#include <memory>

namespace qwen3_speech {

/// Concrete AudioTokenizer implementation.
///
/// Handles encode (audio → discrete codes) and decode (codes → audio).
///
/// Thread-safety: thread-compatible (one thread at a time per instance).
class AudioTokenizerImpl final : public AudioTokenizer {
public:
    AudioTokenizerImpl() = default;
    ~AudioTokenizerImpl() override = default;

    AudioTokenizerImpl(const AudioTokenizerImpl &) = delete;
    AudioTokenizerImpl &operator=(const AudioTokenizerImpl &) = delete;

    /// Load the audio tokenizer model from the manifest.
    Status load(const ModelManifest &manifest, BackendContext *backend);

    // -- AudioTokenizer interface --
    Result<std::vector<int32_t>> encode(const AudioBuffer &audio) override;
    Result<AudioBuffer> decode(const int32_t *codes, size_t count) override;

    int32_t codebook_size() const override { return codebook_size_; }
    int32_t sample_rate() const override { return sample_rate_; }

    bool is_loaded() const { return loaded_; }

private:
    bool loaded_ = false;
    int32_t codebook_size_ = 4096;
    int32_t sample_rate_ = 24000;
    int32_t n_codebooks_ = 16;     // 16 residual VQ codebooks for 12Hz tokenizer
    int32_t frame_rate_ = 12;    // 12 Hz
    BackendContext *backend_ = nullptr;
};

} // namespace qwen3_speech
#endif // QWEN3_SPEECH_TTS_AUDIO_TOKENIZER_IMPL_H
