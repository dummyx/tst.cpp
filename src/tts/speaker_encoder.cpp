#include "speaker_encoder.h"
#include "common/logging.h"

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

Status SpeakerEncoder::load(const ModelManifest &manifest, BackendContext *backend) {
    auto it_dim = manifest.metadata.find("speaker_embedding_dim");
    if (it_dim != manifest.metadata.end()) {
        embedding_dim_ = std::stoi(it_dim->second);
    }

    backend_ = backend;
    loaded_ = true;

    QWEN3_LOG_INFO("speaker_encoder: loaded deterministic fallback (embedding_dim=%d, backend=%s)",
                   embedding_dim_, backend ? backend->name() : "none");

    return Status::ok();
}

// ---------------------------------------------------------------------------
// Extract
// ---------------------------------------------------------------------------

Result<SpeakerEmbedding> SpeakerEncoder::extract(const AudioBuffer &audio) {
    if (!loaded_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "speaker encoder not loaded");
    }
    if (audio.empty()) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "speaker encoder: audio buffer is empty");
    }

    std::vector<float> mono;
    mono.reserve(audio.sample_count() / static_cast<size_t>(std::max(1, audio.channels())));
    if (audio.channels() <= 1) {
        mono.assign(audio.samples().begin(), audio.samples().end());
    } else {
        for (size_t i = 0; i + static_cast<size_t>(audio.channels()) <= audio.sample_count();
             i += static_cast<size_t>(audio.channels())) {
            float sum = 0.0f;
            for (int32_t ch = 0; ch < audio.channels(); ++ch) {
                sum += audio.samples()[i + static_cast<size_t>(ch)];
            }
            mono.push_back(sum / static_cast<float>(audio.channels()));
        }
    }

    std::vector<float> embed(static_cast<size_t>(embedding_dim_), 0.0f);
    const size_t segment_count = embed.size();
    const size_t samples_per_segment = std::max<size_t>(1, mono.size() / std::max<size_t>(1, segment_count));
    float total_energy = 0.0f;

    for (size_t seg = 0; seg < segment_count; ++seg) {
        const size_t begin = std::min(seg * samples_per_segment, mono.size());
        const size_t end = std::min(mono.size(), begin + samples_per_segment);
        if (begin >= end) {
            break;
        }

        float sum = 0.0f;
        float sum_abs = 0.0f;
        float sum_sq = 0.0f;
        float zero_crossings = 0.0f;
        for (size_t i = begin; i < end; ++i) {
            const float sample = mono[i];
            sum += sample;
            sum_abs += std::fabs(sample);
            sum_sq += sample * sample;
            if (i > begin && ((mono[i - 1] >= 0.0f) != (sample >= 0.0f))) {
                zero_crossings += 1.0f;
            }
        }

        const float inv = 1.0f / static_cast<float>(end - begin);
        const float mean = sum * inv;
        const float abs_mean = sum_abs * inv;
        const float energy = std::sqrt(sum_sq * inv);
        const float zcr = zero_crossings * inv;
        embed[seg] = mean * 0.25f + abs_mean * 0.35f + energy * 0.30f + zcr * 0.10f;
        total_energy += embed[seg] * embed[seg];
    }

    if (total_energy > 0.0f) {
        const float norm = 1.0f / std::sqrt(total_energy);
        for (float &value : embed) {
            value *= norm;
        }
    }

    return SpeakerEmbedding(std::move(embed));
}

// ---------------------------------------------------------------------------
// Serialize / Deserialize
// ---------------------------------------------------------------------------

Result<std::vector<uint8_t>> SpeakerEncoder::serialize(const SpeakerEmbedding &embed) {
    const float *data = embed.data();
    size_t dim = embed.dim();
    if (!data || dim == 0) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "cannot serialize empty speaker embedding");
    }
    std::vector<uint8_t> buf(dim * sizeof(float));
    std::memcpy(buf.data(), data, buf.size());
    return buf;
}

Result<SpeakerEmbedding> SpeakerEncoder::deserialize(const uint8_t *data, size_t size) {
    if (!data || size == 0 || size % sizeof(float) != 0) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "invalid speaker embedding data");
    }
    size_t dim = size / sizeof(float);
    std::vector<float> vals(dim);
    std::memcpy(vals.data(), data, size);
    return SpeakerEmbedding(std::move(vals));
}

} // namespace qwen3_speech
