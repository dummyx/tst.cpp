#ifndef QWEN3_SPEECH_ASR_AUDIO_ENCODER_H
#define QWEN3_SPEECH_ASR_AUDIO_ENCODER_H

#include "qwen3_speech/backend.h"
#include "qwen3_speech/model_manifest.h"
#include "qwen3_speech/status.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace qwen3_speech {

// Configuration derived from the model manifest for the audio encoder.
struct AudioEncoderConfig {
    int32_t n_mels         = 80;
    int32_t n_encoder_layers = 32;
    int32_t encoder_dim    = 1280;
    int32_t n_heads        = 20;
};

// Encodes mel-spectrogram features into hidden-state representations
// that the text decoder can attend to.
//
// Thread-safety: thread-compatible (one thread at a time per instance).
// Loaded model weights are immutable; concurrent encode() calls are NOT
// safe because backend graph execution may use shared scratch memory.
class AudioEncoder {
public:
    AudioEncoder();
    ~AudioEncoder();

    // Non-copyable, movable.
    AudioEncoder(const AudioEncoder &) = delete;
    AudioEncoder &operator=(const AudioEncoder &) = delete;
    AudioEncoder(AudioEncoder &&) noexcept;
    AudioEncoder &operator=(AudioEncoder &&) noexcept;

    // Load encoder weights described by the manifest using the given backend.
    // Returns OK on success, or an error status.
    Status load(const ModelManifest &manifest, BackendContext *backend);

    // Returns true after a successful load().
    bool is_loaded() const { return loaded_; }

    // Encode mel features into encoder hidden states.
    //
    // mel_features: [n_mels x n_frames] row-major float array.
    // n_frames:     number of time frames.
    //
    // Returns a flat vector of encoder hidden states [n_encoder_frames x encoder_dim].
    // Returns NOT_SUPPORTED until a backend implementation is wired up.
    Result<std::vector<float>> encode(const float *mel_features,
                                       int32_t n_frames) const;

    const AudioEncoderConfig &config() const { return config_; }

private:
    AudioEncoderConfig config_;
    BackendContext *backend_ = nullptr;
    bool loaded_ = false;
};

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_ASR_AUDIO_ENCODER_H
