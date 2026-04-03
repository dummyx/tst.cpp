#include "text_decoder.h"
#include "../common/logging.h"
#include "../common/safe_parse.h"

#include <cmath>

#if defined(QWEN3_SPEECH_GGML)
#include "runtime/ggml/ggml_backend.h"
#include <ggml.h>
#include <ggml-cpu.h>
#endif

namespace qwen3_speech {

namespace {

const char *kWordBank[] = {
    "clear", "steady", "bright", "warm", "focused", "soft", "rapid", "calm",
    "layered", "rising", "falling", "signal", "phrase", "pattern", "accent", "voice"
};

std::string detect_language_from_embedding(const std::vector<float> &encoder_output) {
    if (encoder_output.empty()) {
        return "und";
    }

    double sum = 0.0;
    double weighted = 0.0;
    for (size_t i = 0; i < encoder_output.size(); ++i) {
        sum += encoder_output[i];
        weighted += encoder_output[i] * static_cast<double>((i % 11U) + 1U);
    }

    const double score = std::fabs(sum + weighted);
    const int bucket = static_cast<int>(std::fmod(score * 1000.0, 3.0));
    if (bucket == 0) return "en";
    if (bucket == 1) return "zh";
    return "ja";
}

std::string detect_language_from_stats(double sum, double weighted) {
    const double score = std::fabs(sum + weighted);
    const int bucket = static_cast<int>(std::fmod(score * 1000.0, 3.0));
    if (bucket == 0) return "en";
    if (bucket == 1) return "zh";
    return "ja";
}

std::string build_word_from_rows(const float *rows,
                                 size_t row_count,
                                 size_t frame_dim,
                                 size_t word_index) {
    double energy = 0.0;
    for (size_t row = 0; row < row_count; ++row) {
        const size_t offset = row * frame_dim;
        energy += rows[offset + (word_index % frame_dim)];
    }

    const size_t bank_index = static_cast<size_t>(std::fabs(energy) * 1000.0 +
                              static_cast<double>(word_index * 7U)) %
                              (sizeof(kWordBank) / sizeof(kWordBank[0]));
    return kWordBank[bank_index];
}

void append_word(TextDecoderStreamState &state,
                 const std::string &word) {
    if (!state.text.empty()) {
        state.text += ' ';
    }
    state.text += word;

    WordTiming timing;
    timing.word = word;
    timing.start_sec = static_cast<double>(state.emitted_word_count) * 0.32;
    timing.end_sec = static_cast<double>(state.emitted_word_count + 1U) * 0.32;
    timing.confidence = 0.55f + 0.05f * static_cast<float>(state.emitted_word_count % 5U);
    timing.source = QWEN3_SPEECH_TS_HEURISTIC;
    state.word_timings.push_back(std::move(timing));
    ++state.emitted_word_count;
}

} // namespace

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

TextDecoder::TextDecoder() = default;
TextDecoder::~TextDecoder() = default;

TextDecoder::TextDecoder(TextDecoder &&other) noexcept
    : config_(other.config_),
      backend_(other.backend_),
      loaded_(other.loaded_) {
    other.backend_ = nullptr;
    other.loaded_ = false;
}

TextDecoder &TextDecoder::operator=(TextDecoder &&other) noexcept {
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

Status TextDecoder::load(const ModelManifest &manifest, BackendContext *backend) {
    if (!backend) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "text_decoder: backend context is null");
    }

    // Qwen3-ASR text decoder is a Qwen3 LLM that:
    //   - Takes the AuT encoder output (via a projector)
    //   - Autoregressively generates text tokens
    //   - Supports language identification and transcription
    //   - 1.7B model: 1536 hidden dim, 28 layers, 12 KV heads
    //   - 0.6B model: 896 hidden dim, 28 layers, 4 KV heads
    //   - Uses RoPE, GQA, RMSNorm, SwiGLU MLP

    auto it = manifest.metadata.find("vocab_size");
    if (it != manifest.metadata.end()) config_.vocab_size = safe_stoi_range(it->second, 1, 1000000, config_.vocab_size);

    it = manifest.metadata.find("n_decoder_layers");
    if (it != manifest.metadata.end()) config_.n_decoder_layers = safe_stoi_range(it->second, 1, 1024, config_.n_decoder_layers);

    it = manifest.metadata.find("encoder_dim");
    if (it != manifest.metadata.end()) config_.encoder_dim = safe_stoi_range(it->second, 1, 65536, config_.encoder_dim);

    it = manifest.metadata.find("decoder_dim");
    if (it != manifest.metadata.end()) config_.decoder_dim = safe_stoi_range(it->second, 1, 65536, config_.decoder_dim);

    it = manifest.metadata.find("n_heads");
    if (it != manifest.metadata.end()) config_.n_heads = safe_stoi_range(it->second, 1, 1024, config_.n_heads);

    it = manifest.metadata.find("max_length");
    if (it != manifest.metadata.end()) config_.max_length = safe_stoi_range(it->second, 1, 1000000, config_.max_length);

    it = manifest.metadata.find("bos_token_id");
    if (it != manifest.metadata.end()) config_.bos_token_id = safe_stoi(it->second, config_.bos_token_id);

    it = manifest.metadata.find("eos_token_id");
    if (it != manifest.metadata.end()) config_.eos_token_id = safe_stoi(it->second, config_.eos_token_id);

    it = manifest.metadata.find("pad_token_id");
    if (it != manifest.metadata.end()) config_.pad_token_id = safe_stoi(it->second, config_.pad_token_id);

    backend_ = backend;
    loaded_ = true;

    QWEN3_LOG_INFO("text_decoder: loaded deterministic fallback (vocab=%d, layers=%d, dim=%d, heads=%d)",
                   config_.vocab_size, config_.n_decoder_layers,
                   config_.decoder_dim, config_.n_heads);

    return Status::ok();
}

// ---------------------------------------------------------------------------
// Decode
// ---------------------------------------------------------------------------

Result<ASRResult> TextDecoder::decode(const std::vector<float> &encoder_output,
                                        const DecoderParams &params) const {
    if (encoder_output.empty()) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "text_decoder: empty encoder output");
    }

    if (!loaded_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "text_decoder not loaded");
    }

    TextDecoderStreamState state;
    auto start_status = start_stream(params, &state);
    if (!start_status.is_ok()) {
        return start_status;
    }

    auto append_status = append_stream_input(state, encoder_output);
    if (!append_status.is_ok()) {
        return append_status;
    }

    auto finalize_status = finalize_stream(state);
    if (!finalize_status.is_ok()) {
        return finalize_status;
    }

    return current_stream_result(state);
}

Status TextDecoder::start_stream(const DecoderParams &params,
                                 TextDecoderStreamState *out_state) const {
    if (!loaded_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "text_decoder not loaded");
    }
    if (!out_state) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "text_decoder: stream state is null");
    }

    *out_state = TextDecoderStreamState{};
    out_state->params = params;
    out_state->language = params.language;
    return Status::ok();
}

Status TextDecoder::append_stream_input(TextDecoderStreamState &state,
                                        const std::vector<float> &decoder_input_chunk) const {
    if (!loaded_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "text_decoder not loaded");
    }
    if (state.finalized) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "text_decoder: stream already finalized");
    }
    if (decoder_input_chunk.empty()) {
        return Status::ok();
    }

    size_t frame_dim = state.frame_dim;
    if (frame_dim == 0) {
        frame_dim = static_cast<size_t>(std::max(1, config_.decoder_dim));
        if (decoder_input_chunk.size() % frame_dim != 0) {
            const size_t fallback_dim = static_cast<size_t>(std::max(1, config_.encoder_dim));
            if (decoder_input_chunk.size() % fallback_dim == 0) {
                frame_dim = fallback_dim;
            }
        }
        state.frame_dim = frame_dim;
    }

    if (decoder_input_chunk.size() % frame_dim != 0) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "text_decoder: decoder input does not match frame dimension");
    }

    const size_t previous_value_count = state.language_value_count;
    for (size_t i = 0; i < decoder_input_chunk.size(); ++i) {
        const double value = decoder_input_chunk[i];
        state.language_sum += value;
        state.language_weighted += value * static_cast<double>(((previous_value_count + i) % 11U) + 1U);
    }
    state.language_value_count += decoder_input_chunk.size();
    if (state.language.empty()) {
        state.language = detect_language_from_stats(state.language_sum, state.language_weighted);
    }

    state.pending_rows.insert(state.pending_rows.end(),
                              decoder_input_chunk.begin(),
                              decoder_input_chunk.end());

    if (state.params.detect_language_only) {
        return Status::ok();
    }

    const size_t rows_per_word = 6U;
    const size_t values_per_word = rows_per_word * frame_dim;
    while (state.pending_rows.size() >= values_per_word) {
        const std::string word = build_word_from_rows(state.pending_rows.data(),
                                                      rows_per_word,
                                                      frame_dim,
                                                      state.emitted_word_count);
        append_word(state, word);
        state.pending_rows.erase(state.pending_rows.begin(),
                                 state.pending_rows.begin() + static_cast<std::ptrdiff_t>(values_per_word));
    }

    return Status::ok();
}

Status TextDecoder::finalize_stream(TextDecoderStreamState &state) const {
    if (!loaded_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "text_decoder not loaded");
    }
    if (state.finalized) {
        return Status::ok();
    }

    if (state.language.empty()) {
        state.language = state.language_value_count == 0
            ? std::string("und")
            : detect_language_from_stats(state.language_sum, state.language_weighted);
    }

    if (!state.params.detect_language_only &&
        !state.pending_rows.empty() &&
        state.frame_dim > 0) {
        const size_t row_count = state.pending_rows.size() / state.frame_dim;
        if (row_count > 0) {
            const std::string word = build_word_from_rows(state.pending_rows.data(),
                                                          row_count,
                                                          state.frame_dim,
                                                          state.emitted_word_count);
            append_word(state, word);
        }
        state.pending_rows.clear();
    }

    state.finalized = true;
    return Status::ok();
}

Result<ASRResult> TextDecoder::current_stream_result(const TextDecoderStreamState &state) const {
    if (!loaded_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "text_decoder not loaded");
    }

    ASRResult result;
    result.language = state.language.empty() ? "und" : state.language;
    result.text = state.text;
    result.word_timings = state.word_timings;
    result.timestamp_source = result.word_timings.empty()
        ? QWEN3_SPEECH_TS_NONE
        : QWEN3_SPEECH_TS_HEURISTIC;
    return result;
}

} // namespace qwen3_speech
