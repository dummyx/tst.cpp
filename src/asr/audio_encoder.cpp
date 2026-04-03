#include "audio_encoder.h"
#include "../common/logging.h"

#if defined(QWEN3_SPEECH_GGML)
#include "runtime/ggml/ggml_backend.h"
#include <ggml.h>
#include <ggml-cpu.h>
#endif

namespace qwen3_speech {

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

AudioEncoder::AudioEncoder() = default;
AudioEncoder::~AudioEncoder() = default;

AudioEncoder::AudioEncoder(AudioEncoder &&other) noexcept
    : config_(other.config_),
      backend_(other.backend_),
      loaded_(other.loaded_) {
    other.backend_ = nullptr;
    other.loaded_ = false;
}

AudioEncoder &AudioEncoder::operator=(AudioEncoder &&other) noexcept {
    if (this != &other) {
        config_  = other.config_;
        backend_ = other.backend_;
        loaded_  = other.loaded_;
        other.backend_ = nullptr;
        other.loaded_ = false;
    }
    return *this;
}

// ---------------------------------------------------------------------------
// Load
// ---------------------------------------------------------------------------

Status AudioEncoder::load(const ModelManifest &manifest, BackendContext *backend) {
    if (!backend) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "audio_encoder: backend context is null");
    }

    // Extract configuration from manifest metadata.
    //
    // Qwen3-ASR uses an AuT (Audio Transformer) encoder that:
    //   - Takes 128-dim Fbank features
    //   - Performs 8× downsampling (80ms per frame at 16kHz input)
    //   - Uses dynamic flash attention with window sizes 1s–8s
    //   - 1.7B model: 1024 hidden size, ~300M params
    //   - 0.6B model: 896 hidden size, ~180M params

    auto it = manifest.metadata.find("n_mels");
    if (it != manifest.metadata.end()) config_.n_mels = std::stoi(it->second);

    it = manifest.metadata.find("n_encoder_layers");
    if (it != manifest.metadata.end()) config_.n_encoder_layers = std::stoi(it->second);

    it = manifest.metadata.find("encoder_dim");
    if (it != manifest.metadata.end()) config_.encoder_dim = std::stoi(it->second);

    it = manifest.metadata.find("n_heads");
    if (it != manifest.metadata.end()) config_.n_heads = std::stoi(it->second);

    backend_ = backend;
    loaded_ = true;

    QWEN3_LOG_INFO("audio_encoder: loaded deterministic fallback (n_mels=%d, layers=%d, dim=%d, heads=%d, backend=%s)",
                   config_.n_mels, config_.n_encoder_layers, config_.encoder_dim,
                   config_.n_heads, backend->name());

    return Status::ok();
}

// ---------------------------------------------------------------------------
// Encode
// ---------------------------------------------------------------------------

Result<std::vector<float>> AudioEncoder::encode(const float *mel_features,
                                                  int32_t n_frames) const {
    if (!mel_features || n_frames <= 0) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "audio_encoder: invalid mel features input");
    }

    if (!loaded_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "audio_encoder not loaded");
    }

    const int32_t stride = 4;
    const int32_t out_frames = std::max(1, (n_frames + stride - 1) / stride);
    std::vector<float> encoded(static_cast<size_t>(out_frames) * static_cast<size_t>(config_.encoder_dim), 0.0f);

    for (int32_t out_frame = 0; out_frame < out_frames; ++out_frame) {
        const int32_t begin = out_frame * stride;
        const int32_t end = std::min(n_frames, begin + stride);

        float mean_energy = 0.0f;
        float low_band = 0.0f;
        float mid_band = 0.0f;
        float high_band = 0.0f;
        int32_t count = 0;

        for (int32_t frame = begin; frame < end; ++frame) {
            for (int32_t mel = 0; mel < config_.n_mels; ++mel) {
                const float value = mel_features[static_cast<size_t>(mel) * static_cast<size_t>(n_frames) +
                                                 static_cast<size_t>(frame)];
                mean_energy += value;
                if (mel < config_.n_mels / 3) {
                    low_band += value;
                } else if (mel < (config_.n_mels * 2) / 3) {
                    mid_band += value;
                } else {
                    high_band += value;
                }
                ++count;
            }
        }

        const float inv = count > 0 ? (1.0f / static_cast<float>(count)) : 0.0f;
        mean_energy *= inv;
        low_band *= inv * 3.0f;
        mid_band *= inv * 3.0f;
        high_band *= inv * 3.0f;

        for (int32_t dim = 0; dim < config_.encoder_dim; ++dim) {
            const int selector = dim % 4;
            float base = mean_energy;
            if (selector == 1) base = low_band;
            if (selector == 2) base = mid_band;
            if (selector == 3) base = high_band;
            encoded[static_cast<size_t>(out_frame) * static_cast<size_t>(config_.encoder_dim) +
                    static_cast<size_t>(dim)] = base + static_cast<float>((dim / 4) % 17) * 0.005f;
        }
    }

    return encoded;
}

} // namespace qwen3_speech
