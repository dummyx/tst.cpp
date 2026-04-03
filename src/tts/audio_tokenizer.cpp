#include "audio_tokenizer.h"
#include "common/logging.h"

#include <algorithm>
#include <cmath>

#if defined(QWEN3_SPEECH_GGML)
#include "runtime/ggml/ggml_backend.h"
#include <ggml.h>
#include <ggml-cpu.h>
#endif

namespace qwen3_speech {

namespace {

constexpr float kPi = 3.14159265358979323846f;

int32_t clamp_code(int64_t value, int32_t codebook_size) {
    if (codebook_size <= 0) {
        return 0;
    }
    const int64_t mod = value % static_cast<int64_t>(codebook_size);
    return static_cast<int32_t>(mod < 0 ? mod + codebook_size : mod);
}

} // namespace

// ---------------------------------------------------------------------------
// Load
// ---------------------------------------------------------------------------

Status AudioTokenizerImpl::load(const ModelManifest &manifest,
                                  BackendContext *backend) {
    if (!backend) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "audio_tokenizer: backend context is null");
    }

    // Extract configuration from manifest metadata.
    auto it_cb = manifest.metadata.find("codebook_size");
    if (it_cb != manifest.metadata.end()) {
        codebook_size_ = std::stoi(it_cb->second);
    }

    auto it_sr = manifest.metadata.find("sample_rate");
    if (it_sr != manifest.metadata.end()) {
        sample_rate_ = std::stoi(it_sr->second);
    }

    auto it_nq = manifest.metadata.find("n_codebooks");
    if (it_nq != manifest.metadata.end()) {
        n_codebooks_ = std::stoi(it_nq->second);
    }

    auto it_fr = manifest.metadata.find("frame_rate");
    if (it_fr != manifest.metadata.end()) {
        frame_rate_ = std::stoi(it_fr->second);
    }

    backend_ = backend;

    if (manifest.sample_rate > 0) {
        sample_rate_ = manifest.sample_rate;
    }

    loaded_ = true;

    QWEN3_LOG_INFO("audio_tokenizer: loaded deterministic fallback (codebook_size=%d, n_codebooks=%d, "
                   "sample_rate=%d, frame_rate=%d, backend=%s)",
                   codebook_size_, n_codebooks_, sample_rate_, frame_rate_,
                   backend->name());

    return Status(QWEN3_SPEECH_STATUS_OK);
}

// ---------------------------------------------------------------------------
// Encode: audio → discrete codes
// ---------------------------------------------------------------------------

Result<std::vector<int32_t>> AudioTokenizerImpl::encode(const AudioBuffer &audio) {
    if (!loaded_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "audio_tokenizer not loaded");
    }
    if (audio.empty()) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "audio_tokenizer: audio buffer is empty");
    }
    if (audio.channels() != 1) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "audio_tokenizer: expected mono audio");
    }
    if (audio.sample_rate() != sample_rate_) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "audio_tokenizer: sample rate does not match manifest");
    }

    const size_t frame_samples = static_cast<size_t>(
        std::max(1, sample_rate_ / std::max(1, frame_rate_)));
    const size_t frame_count = std::max<size_t>(
        1, (audio.sample_count() + frame_samples - 1U) / frame_samples);

    std::vector<int32_t> codes(frame_count * static_cast<size_t>(n_codebooks_), 0);
    for (size_t frame = 0; frame < frame_count; ++frame) {
        const size_t begin = frame * frame_samples;
        const size_t end = std::min(audio.sample_count(), begin + frame_samples);
        if (begin >= end) {
            continue;
        }

        double mean = 0.0;
        double abs_mean = 0.0;
        double energy = 0.0;
        double zcr = 0.0;
        float prev = audio.data()[begin];
        for (size_t i = begin; i < end; ++i) {
            const float sample = audio.data()[i];
            mean += sample;
            abs_mean += std::fabs(sample);
            energy += static_cast<double>(sample) * static_cast<double>(sample);
            if (i > begin) {
                const bool flipped = (prev < 0.0f && sample >= 0.0f) ||
                                     (prev >= 0.0f && sample < 0.0f);
                zcr += flipped ? 1.0 : 0.0;
            }
            prev = sample;
        }

        const double count = static_cast<double>(end - begin);
        mean /= count;
        abs_mean /= count;
        energy /= count;
        zcr /= std::max(1.0, count - 1.0);

        for (int32_t codebook = 0; codebook < n_codebooks_; ++codebook) {
            const double phase = static_cast<double>(codebook + 1) * 0.73;
            const int64_t raw =
                static_cast<int64_t>(std::llround((mean + phase) * 257.0)) +
                static_cast<int64_t>(std::llround(abs_mean * 911.0)) +
                static_cast<int64_t>(std::llround(energy * 1531.0)) +
                static_cast<int64_t>(std::llround(zcr * 613.0)) +
                static_cast<int64_t>(frame * 131U) +
                static_cast<int64_t>(codebook * 977U);
            codes[frame * static_cast<size_t>(n_codebooks_) +
                  static_cast<size_t>(codebook)] = clamp_code(raw, codebook_size_);
        }
    }

    return codes;
}

// ---------------------------------------------------------------------------
// Decode: discrete codes → audio
// ---------------------------------------------------------------------------

Result<AudioBuffer> AudioTokenizerImpl::decode(const int32_t *codes, size_t count) {
    if (!loaded_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "audio_tokenizer not loaded");
    }
    if (!codes || count == 0) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "audio_tokenizer: codes are empty");
    }

    const size_t frame_count = std::max<size_t>(
        1, (count + static_cast<size_t>(n_codebooks_) - 1U) /
               static_cast<size_t>(n_codebooks_));
    const size_t frame_samples = static_cast<size_t>(
        std::max(1, sample_rate_ / std::max(1, frame_rate_)));

    AudioBuffer audio(sample_rate_, 1);
    audio.resize(frame_count * frame_samples);

    for (size_t frame = 0; frame < frame_count; ++frame) {
        double amplitude = 0.08;
        double base_frequency = 110.0;
        double shimmer = 0.0;

        for (int32_t codebook = 0; codebook < n_codebooks_; ++codebook) {
            const size_t index =
                frame * static_cast<size_t>(n_codebooks_) + static_cast<size_t>(codebook);
            if (index >= count) {
                break;
            }
            const double normalized = static_cast<double>(
                clamp_code(codes[index], codebook_size_)) /
                static_cast<double>(std::max(1, codebook_size_ - 1));
            amplitude += 0.007 * normalized;
            base_frequency += (18.0 + static_cast<double>(codebook) * 6.0) * normalized;
            shimmer += (normalized - 0.5) * 0.025;
        }

        for (size_t sample = 0; sample < frame_samples; ++sample) {
            const size_t out_index = frame * frame_samples + sample;
            const float t = static_cast<float>(sample) / static_cast<float>(sample_rate_);
            const float envelope = 0.5f - 0.5f * std::cos(
                2.0f * kPi * static_cast<float>(sample) /
                static_cast<float>(std::max<size_t>(1, frame_samples - 1U)));
            const float fundamental = std::sin(
                2.0f * kPi * static_cast<float>(base_frequency) * t);
            const float harmonic = std::sin(
                2.0f * kPi * static_cast<float>(base_frequency * 1.97) * t +
                static_cast<float>(shimmer * static_cast<double>(sample)));
            const float air = std::sin(
                2.0f * kPi * static_cast<float>(base_frequency * 3.11) * t);
            audio.samples()[out_index] = std::clamp(
                static_cast<float>(amplitude) *
                    (0.65f * fundamental + 0.25f * harmonic + 0.10f * air) *
                    envelope,
                -0.95f,
                0.95f);
        }
    }

    return audio;
}

} // namespace qwen3_speech
