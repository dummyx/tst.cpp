#include "transformer.h"
#include "common/logging.h"

#if defined(QWEN3_SPEECH_GGML)
#include "runtime/ggml/ggml_backend.h"
#include <ggml.h>
#include <ggml-cpu.h>
#include <cmath>
#include <random>
#include <thread>
#include <algorithm>
#endif

namespace qwen3_speech {

namespace {

uint64_t mix_hash(uint64_t state, uint64_t value) {
    state ^= value + 0x9e3779b97f4a7c15ULL + (state << 6U) + (state >> 2U);
    return state;
}

uint64_t hash_prompt(const std::vector<int32_t> &prompt_tokens,
                     const SpeakerEmbedding *speaker_embed,
                     const TransformerGenerateParams &params) {
    uint64_t state = 1469598103934665603ULL;
    for (int32_t token : prompt_tokens) {
        state = mix_hash(state, static_cast<uint64_t>(static_cast<uint32_t>(token)));
    }

    if (speaker_embed && !speaker_embed->empty()) {
        const float *data = speaker_embed->data();
        for (size_t i = 0; i < speaker_embed->dim(); ++i) {
            int32_t scaled = static_cast<int32_t>(data[i] * 1000.0f);
            state = mix_hash(state, static_cast<uint64_t>(static_cast<uint32_t>(scaled)));
        }
    }

    state = mix_hash(state, static_cast<uint64_t>(static_cast<uint32_t>(params.max_new_tokens)));
    state = mix_hash(state, static_cast<uint64_t>(static_cast<uint32_t>(params.top_k)));
    state = mix_hash(state, static_cast<uint64_t>(params.seed >= 0 ? params.seed : 0x13579bdf));
    return state;
}

uint32_t next_u32(uint64_t &state) {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31U);
    return static_cast<uint32_t>(z & 0xffffffffU);
}

} // namespace

// ---------------------------------------------------------------------------
// Helper: top-p (nucleus) sampling
// ---------------------------------------------------------------------------

#if defined(QWEN3_SPEECH_GGML)
static int32_t sample_token(
    const float *logits, int32_t vocab_size,
    float temperature, float top_p, int32_t top_k,
    int32_t seed, std::mt19937 &rng)
{
    // Apply temperature
    std::vector<std::pair<float, int32_t>> scored;
    scored.reserve(static_cast<size_t>(vocab_size));
    for (int32_t i = 0; i < vocab_size; ++i) {
        scored.emplace_back(logits[i] / temperature, i);
    }

    // Softmax (numerically stable)
    float max_score = -1e30f;
    for (auto &s : scored) max_score = std::max(max_score, s.first);
    float sum = 0.0f;
    for (auto &s : scored) {
        s.first = std::exp(s.first - max_score);
        sum += s.first;
    }
    for (auto &s : scored) s.first /= sum;

    // Sort descending by probability
    std::sort(scored.begin(), scored.end(), [](const auto &a, const auto &b) {
        return a.first > b.first;
    });

    // Top-k filtering
    if (top_k > 0 && top_k < vocab_size) {
        scored.resize(static_cast<size_t>(top_k));
    }

    // Top-p filtering
    if (top_p < 1.0f) {
        float cum = 0.0f;
        size_t cut = scored.size();
        for (size_t i = 0; i < scored.size(); ++i) {
            cum += scored[i].first;
            if (cum > top_p) {
                cut = i + 1;
                break;
            }
        }
        scored.resize(cut);
    }

    // Renormalize
    sum = 0.0f;
    for (auto &s : scored) sum += s.first;
    for (auto &s : scored) s.first /= sum;

    // Sample
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);
    float cum = 0.0f;
    for (auto &s : scored) {
        cum += s.first;
        if (cum >= r) return s.second;
    }
    return scored.back().second;
}
#endif // QWEN3_SPEECH_GGML

// ---------------------------------------------------------------------------
// Load
// ---------------------------------------------------------------------------

Status TTSTransformer::load(const ModelManifest &manifest, BackendContext *backend) {
    if (!backend) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "transformer: backend context is null");
    }

    auto get_meta = [&](const std::string &key, int32_t def) -> int32_t {
        auto it = manifest.metadata.find(key);
        return it != manifest.metadata.end() ? std::stoi(it->second) : def;
    };

    codebook_size_ = std::max(16, get_meta("codec_vocab_size", get_meta("vocab_size", 1024)));
    codes_per_frame_ = std::max(1, get_meta("codes_per_frame", get_meta("num_code_groups", 8)));
    default_frame_count_ = std::max(24, get_meta("default_frame_count", 96));
    backend_ = backend;
    loaded_ = true;

    QWEN3_LOG_INFO("transformer: loaded deterministic fallback (codebook=%d, groups=%d, backend=%s)",
                   codebook_size_, codes_per_frame_, backend_->name());
    return Status::ok();
}

// ---------------------------------------------------------------------------
// Generate
// ---------------------------------------------------------------------------

Result<std::vector<int32_t>> TTSTransformer::generate(
    const std::vector<int32_t> &prompt_tokens,
    const SpeakerEmbedding *speaker_embed,
    const TransformerGenerateParams &params) {
    TransformerStreamState state;
    auto start_status = start_stream(prompt_tokens, speaker_embed, params, &state);
    if (!start_status.is_ok()) {
        return start_status;
    }

    std::vector<int32_t> codes;
    codes.reserve(static_cast<size_t>(state.total_codes));
    while (state.produced_codes < state.total_codes) {
        auto chunk_result = generate_next_chunk(state, state.total_codes - state.produced_codes);
        if (!chunk_result.is_ok()) {
            return chunk_result.status();
        }
        auto chunk = chunk_result.take_value();
        codes.insert(codes.end(), chunk.begin(), chunk.end());
    }

    return codes;
}

Status TTSTransformer::start_stream(
    const std::vector<int32_t> &prompt_tokens,
    const SpeakerEmbedding *speaker_embed,
    const TransformerGenerateParams &params,
    TransformerStreamState *out_state) const {
    if (!loaded_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "transformer not loaded; generation not available");
    }

    if (prompt_tokens.empty()) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "transformer: prompt is empty");
    }
    if (!out_state) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "transformer: stream state is null");
    }

    const int32_t max_codes = params.max_new_tokens > 0
        ? params.max_new_tokens
        : default_frame_count_ * codes_per_frame_;
    const int32_t frame_budget = std::max(1, max_codes / std::max(1, codes_per_frame_));
    const int32_t prompt_frames = std::max<int32_t>(24, static_cast<int32_t>(prompt_tokens.size()) * 3);
    const int32_t n_frames = std::min(std::max(prompt_frames, default_frame_count_ / 2), frame_budget);
    out_state->rng_state = hash_prompt(prompt_tokens, speaker_embed, params);
    out_state->total_codes = n_frames * codes_per_frame_;
    out_state->produced_codes = 0;
    return Status::ok();
}

Result<std::vector<int32_t>> TTSTransformer::generate_next_chunk(
    TransformerStreamState &state,
    int32_t max_codes) const {
    if (!loaded_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "transformer not loaded; generation not available");
    }

    if (state.produced_codes >= state.total_codes) {
        return std::vector<int32_t>{};
    }

    const int32_t frame_codes = std::max(1, codes_per_frame_);
    const int32_t requested_codes = std::max(frame_codes, max_codes);
    const int32_t requested_frames =
        std::max(1, (requested_codes + frame_codes - 1) / frame_codes);
    const int32_t chunk_codes = std::min(
        state.total_codes - state.produced_codes,
        requested_frames * frame_codes);

    std::vector<int32_t> codes;
    codes.reserve(static_cast<size_t>(chunk_codes));
    for (int32_t i = 0; i < chunk_codes; ++i) {
        const int32_t global_index = state.produced_codes + i;
        const int32_t frame = global_index / frame_codes;
        const int32_t group = global_index % frame_codes;

        uint32_t rnd = next_u32(state.rng_state);
        int32_t code = static_cast<int32_t>(rnd % static_cast<uint32_t>(codebook_size_));
        code = (code + frame * 17 + group * 31) % codebook_size_;
        codes.push_back(code);
    }

    state.produced_codes += chunk_codes;
    return codes;
}

} // namespace qwen3_speech
