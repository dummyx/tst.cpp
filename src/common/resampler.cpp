#include "resampler.h"
#include "logging.h"

#include <cmath>
#include <vector>

namespace qwen3_speech {

AudioBuffer Resampler::mix_to_mono(const AudioBuffer &input) {
    if (input.channels() <= 1) {
        return input;
    }

    int32_t ch = input.channels();
    size_t frames = input.sample_count() / static_cast<size_t>(ch);
    std::vector<float> mono(frames);
    const float *src = input.data();

    float inv_ch = 1.0f / static_cast<float>(ch);
    for (size_t i = 0; i < frames; ++i) {
        float sum = 0.0f;
        for (int32_t c = 0; c < ch; ++c) {
            sum += src[i * ch + c];
        }
        mono[i] = sum * inv_ch;
    }

    return AudioBuffer(std::move(mono), input.sample_rate(), 1);
}

Result<AudioBuffer> Resampler::resample(const AudioBuffer &input, int32_t target_rate) {
    if (input.empty()) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "cannot resample empty buffer");
    }
    if (target_rate <= 0) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "target sample rate must be positive");
    }

    AudioBuffer mono = (input.channels() > 1) ? mix_to_mono(input) : input;

    if (mono.sample_rate() == target_rate) {
        return mono;
    }

    return resample(mono.data(), mono.sample_count(),
                    mono.sample_rate(), target_rate, 1);
}

Result<AudioBuffer> Resampler::resample(const float *data, size_t sample_count,
                                         int32_t source_rate, int32_t target_rate,
                                         int32_t channels) {
    if (data == nullptr || sample_count == 0) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "null or empty input data");
    }
    if (source_rate <= 0 || target_rate <= 0) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "sample rates must be positive");
    }
    if (channels < 1) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "channels must be >= 1");
    }

    size_t frames_in = sample_count / static_cast<size_t>(channels);
    if (frames_in == 0) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "no complete frames in input");
    }

    if (source_rate == target_rate) {
        std::vector<float> copy(data, data + sample_count);
        return AudioBuffer(std::move(copy), target_rate, channels);
    }

    double ratio = static_cast<double>(target_rate) / static_cast<double>(source_rate);
    size_t frames_out = static_cast<size_t>(std::ceil(static_cast<double>(frames_in) * ratio));
    if (frames_out == 0) {
        frames_out = 1;
    }

    // Protect against absurd allocations.
    constexpr size_t max_output_samples = 1ULL << 30; // ~1 billion samples
    if (frames_out * static_cast<size_t>(channels) > max_output_samples) {
        return Status(QWEN3_SPEECH_STATUS_OUT_OF_MEMORY,
                      "resampled output would be too large");
    }

    std::vector<float> out(frames_out * static_cast<size_t>(channels));

    double step = static_cast<double>(source_rate) / static_cast<double>(target_rate);

    for (int32_t c = 0; c < channels; ++c) {
        for (size_t i = 0; i < frames_out; ++i) {
            double src_pos = static_cast<double>(i) * step;
            size_t idx0 = static_cast<size_t>(src_pos);
            double frac = src_pos - static_cast<double>(idx0);

            size_t idx1 = idx0 + 1;
            if (idx1 >= frames_in) {
                idx1 = frames_in - 1;
            }
            if (idx0 >= frames_in) {
                idx0 = frames_in - 1;
            }

            float s0 = data[idx0 * channels + c];
            float s1 = data[idx1 * channels + c];
            out[i * channels + c] = static_cast<float>(
                static_cast<double>(s0) * (1.0 - frac) + static_cast<double>(s1) * frac);
        }
    }

    QWEN3_LOG_DEBUG("resampled %zu frames (%d Hz) -> %zu frames (%d Hz)",
                    frames_in, source_rate, frames_out, target_rate);

    return AudioBuffer(std::move(out), target_rate, channels);
}

} // namespace qwen3_speech
