#include "audio_injection.h"
#include "../common/logging.h"
#include "../common/safe_parse.h"

#include <algorithm>
#include <cmath>

#if defined(QWEN3_SPEECH_GGML)
#include "runtime/ggml/ggml_backend.h"
#include <ggml.h>
#include <ggml-cpu.h>
#endif

namespace qwen3_speech {

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

AudioInjection::AudioInjection() = default;
AudioInjection::~AudioInjection() = default;

AudioInjection::AudioInjection(AudioInjection &&other) noexcept
    : config_(other.config_),
      backend_(other.backend_),
      loaded_(other.loaded_) {
    other.backend_ = nullptr;
    other.loaded_ = false;
}

AudioInjection &AudioInjection::operator=(AudioInjection &&other) noexcept {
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

Status AudioInjection::load(const ModelManifest &manifest, BackendContext *backend) {
    if (!backend) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "audio_injection: backend context is null");
    }

    // Extract config from manifest metadata.
    auto it = manifest.metadata.find("encoder_dim");
    if (it != manifest.metadata.end()) config_.encoder_dim = safe_stoi_range(it->second, 1, 65536, config_.encoder_dim);

    it = manifest.metadata.find("decoder_dim");
    if (it != manifest.metadata.end()) config_.decoder_dim = safe_stoi_range(it->second, 1, 65536, config_.decoder_dim);

    it = manifest.metadata.find("n_audio_tokens");
    if (it != manifest.metadata.end()) config_.n_audio_tokens = safe_stoi_range(it->second, 0, 1000000, config_.n_audio_tokens);

    backend_ = backend;
    loaded_ = true;

    QWEN3_LOG_INFO("audio_injection: loaded deterministic fallback (enc_dim=%d, dec_dim=%d, n_audio_tokens=%d, backend=%s)",
                   config_.encoder_dim, config_.decoder_dim, config_.n_audio_tokens, backend->name());

    return Status::ok();
}

// ---------------------------------------------------------------------------
// Prepare combined representation
// ---------------------------------------------------------------------------

Result<std::vector<float>> AudioInjection::prepare(
    const std::vector<float> &encoder_output,
    const std::vector<int32_t> &text_tokens) const {
    if (!loaded_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "audio_injection not loaded");
    }
    if (encoder_output.empty()) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "audio_injection: encoder output is empty");
    }
    if (config_.encoder_dim <= 0 || config_.decoder_dim <= 0) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_MODEL,
                      "audio_injection: invalid encoder/decoder dimensions");
    }
    if (encoder_output.size() % static_cast<size_t>(config_.encoder_dim) != 0) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "audio_injection: encoder output does not match encoder_dim");
    }

    const size_t frame_count = encoder_output.size() / static_cast<size_t>(config_.encoder_dim);
    const size_t projected_frames = config_.n_audio_tokens > 0
        ? std::min(frame_count, static_cast<size_t>(config_.n_audio_tokens))
        : frame_count;
    const size_t total_rows = projected_frames + text_tokens.size();

    // Guard against absurd allocations (overflow or excessive size).
    constexpr size_t max_elements = 1ULL << 30; // ~1 billion floats
    const size_t decoder_dim = static_cast<size_t>(config_.decoder_dim);
    if (total_rows > max_elements / decoder_dim) {
        return Status(QWEN3_SPEECH_STATUS_OUT_OF_MEMORY,
                      "audio_injection: combined representation would be too large");
    }

    std::vector<float> combined(total_rows * decoder_dim, 0.0f);

    for (size_t frame = 0; frame < projected_frames; ++frame) {
        const size_t src_offset = frame * static_cast<size_t>(config_.encoder_dim);
        const size_t dst_offset = frame * static_cast<size_t>(config_.decoder_dim);

        double mean = 0.0;
        double energy = 0.0;
        for (int32_t dim = 0; dim < config_.encoder_dim; ++dim) {
            const float value = encoder_output[src_offset + static_cast<size_t>(dim)];
            mean += value;
            energy += static_cast<double>(value) * static_cast<double>(value);
        }
        mean /= static_cast<double>(config_.encoder_dim);
        energy = std::sqrt(energy / static_cast<double>(config_.encoder_dim));

        for (int32_t dim = 0; dim < config_.decoder_dim; ++dim) {
            const float base = encoder_output[src_offset +
                static_cast<size_t>(dim % config_.encoder_dim)];
            const float scale = 0.82f + 0.02f * static_cast<float>(dim % 7);
            const float bias = static_cast<float>(mean * 0.15 + energy * 0.08);
            combined[dst_offset + static_cast<size_t>(dim)] =
                std::tanh(base * scale + bias);
        }
    }

    for (size_t token_index = 0; token_index < text_tokens.size(); ++token_index) {
        const size_t row = projected_frames + token_index;
        const size_t dst_offset = row * static_cast<size_t>(config_.decoder_dim);
        const int32_t token = text_tokens[token_index];
        const float token_base = static_cast<float>((token % 997 + 997) % 997) / 996.0f;

        for (int32_t dim = 0; dim < config_.decoder_dim; ++dim) {
            const float phase = static_cast<float>((dim % 19) + 1) * 0.11f;
            combined[dst_offset + static_cast<size_t>(dim)] =
                std::sin(token_base * phase * static_cast<float>(token_index + 1U)) * 0.75f;
        }
    }

    return combined;
}

} // namespace qwen3_speech
