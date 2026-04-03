#include "vocoder.h"
#include "common/logging.h"

#include <algorithm>
#include <cmath>

#if defined(QWEN3_SPEECH_GGML)
#include "runtime/ggml/ggml_backend.h"
#include <ggml.h>
#include <ggml-cpu.h>
#endif

namespace qwen3_speech {

// ---------------------------------------------------------------------------
// Load
// ---------------------------------------------------------------------------

Status Vocoder::load(const ModelManifest &manifest, BackendContext *backend) {
    auto it_sr = manifest.metadata.find("sample_rate");
    if (it_sr != manifest.metadata.end()) {
        sample_rate_ = std::stoi(it_sr->second);
    }

    int32_t frame_rate = 50;
    auto it_frame_rate = manifest.metadata.find("frame_rate");
    if (it_frame_rate != manifest.metadata.end()) {
        frame_rate = std::max(1, std::stoi(it_frame_rate->second));
    }
    frame_samples_ = std::max(1, sample_rate_ / frame_rate);

    auto it_groups = manifest.metadata.find("codes_per_frame");
    if (it_groups != manifest.metadata.end()) {
        codes_per_frame_ = std::max(1, std::stoi(it_groups->second));
    }

    backend_ = backend;
    loaded_ = true;

    QWEN3_LOG_INFO("vocoder: loaded deterministic fallback (sample_rate=%d, frame_samples=%d, groups=%d)",
                   sample_rate_, frame_samples_, codes_per_frame_);

    return Status::ok();
}

// ---------------------------------------------------------------------------
// Decode
// ---------------------------------------------------------------------------

Result<AudioBuffer> Vocoder::decode(const int32_t *codes, size_t count) {
    if (!loaded_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "vocoder not loaded");
    }
    if (!codes || count == 0) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "vocoder: codes are empty");
    }

    const size_t n_frames = std::max<size_t>(
        1, (count + static_cast<size_t>(codes_per_frame_) - 1U) /
               static_cast<size_t>(codes_per_frame_));
    AudioBuffer audio(sample_rate_, 1);
    audio.resize(n_frames * static_cast<size_t>(frame_samples_));

    constexpr float kTwoPi = 6.28318530717958647692f;
    for (size_t frame = 0; frame < n_frames; ++frame) {
        float amplitude = 0.10f;
        float frequency = 120.0f;
        float tilt = 0.0f;

        for (int32_t group = 0; group < codes_per_frame_; ++group) {
            const size_t idx = frame * static_cast<size_t>(codes_per_frame_) + static_cast<size_t>(group);
            if (idx >= count) {
                break;
            }
            const float norm = static_cast<float>(codes[idx] % 1024) / 1023.0f;
            amplitude += 0.01f * norm;
            frequency += (40.0f + 25.0f * static_cast<float>(group)) * norm;
            tilt += (norm - 0.5f) * 0.04f;
        }

        for (int32_t sample = 0; sample < frame_samples_; ++sample) {
            const size_t out_index = frame * static_cast<size_t>(frame_samples_) + static_cast<size_t>(sample);
            const float t = static_cast<float>(sample) / static_cast<float>(sample_rate_);
            const float phase = kTwoPi * frequency * t;
            float value = amplitude * std::sin(phase);
            value += 0.5f * amplitude * std::sin(phase * 2.03f + tilt * static_cast<float>(sample));
            value += 0.25f * amplitude * std::sin(phase * 3.07f);
            const float env = 0.5f - 0.5f * std::cos(
                kTwoPi * static_cast<float>(sample) / static_cast<float>(std::max(1, frame_samples_ - 1)));
            audio.samples()[out_index] = std::clamp(value * env, -0.95f, 0.95f);
        }
    }

    return audio;
}

Result<AudioBuffer> Vocoder::decode(const std::vector<int32_t> &codes) {
    return decode(codes.data(), codes.size());
}

} // namespace qwen3_speech
