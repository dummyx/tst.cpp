#ifndef QWEN3_SPEECH_ASR_AUDIO_INJECTION_H
#define QWEN3_SPEECH_ASR_AUDIO_INJECTION_H

#include "qwen3_speech/backend.h"
#include "qwen3_speech/model_manifest.h"
#include "qwen3_speech/status.h"

#include <cstdint>
#include <vector>

namespace qwen3_speech {

// Configuration for the audio injection module.
struct AudioInjectionConfig {
    int32_t encoder_dim  = 1280;
    int32_t decoder_dim  = 1280;
    int32_t n_audio_tokens = 0; // 0 = determined at runtime
};

// Qwen3-ASR-specific module that prepares combined encoder/text
// representations for cross-attention or direct injection into
// the decoder input sequence.
//
// This handles the model-specific mechanism by which audio features
// are fused with text token embeddings before or during decoding.
//
// Thread-safety: thread-compatible (one thread at a time).
class AudioInjection {
public:
    AudioInjection();
    ~AudioInjection();

    // Non-copyable, movable.
    AudioInjection(const AudioInjection &) = delete;
    AudioInjection &operator=(const AudioInjection &) = delete;
    AudioInjection(AudioInjection &&) noexcept;
    AudioInjection &operator=(AudioInjection &&) noexcept;

    // Load projection/adapter weights from the manifest.
    Status load(const ModelManifest &manifest, BackendContext *backend);

    // Returns true after a successful load().
    bool is_loaded() const { return loaded_; }

    // Prepare combined representation from encoder output and text tokens.
    //
    // encoder_output: flat float vector of encoder hidden states
    //                 [n_encoder_frames x encoder_dim].
    // text_tokens:    token IDs for decoder prefix / prompt tokens.
    //
    // Returns a flat vector suitable for the decoder's input embedding
    // space [n_combined x decoder_dim].
    Result<std::vector<float>> prepare(const std::vector<float> &encoder_output,
                                        const std::vector<int32_t> &text_tokens) const;

    const AudioInjectionConfig &config() const { return config_; }

private:
    AudioInjectionConfig config_;
    BackendContext *backend_ = nullptr;
    bool loaded_ = false;
};

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_ASR_AUDIO_INJECTION_H
