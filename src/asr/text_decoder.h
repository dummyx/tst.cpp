#ifndef QWEN3_SPEECH_ASR_TEXT_DECODER_H
#define QWEN3_SPEECH_ASR_TEXT_DECODER_H

#include "qwen3_speech/asr.h"
#include "qwen3_speech/backend.h"
#include "qwen3_speech/model_manifest.h"
#include "qwen3_speech/status.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace qwen3_speech {

// Configuration for the ASR text decoder, derived from the model manifest.
struct TextDecoderConfig {
    int32_t vocab_size       = 151936;
    int32_t n_decoder_layers = 32;
    int32_t encoder_dim      = 1280;
    int32_t decoder_dim      = 1280;
    int32_t n_heads          = 20;
    int32_t max_length       = 448;
    int32_t bos_token_id     = 1;
    int32_t eos_token_id     = 2;
    int32_t pad_token_id     = 0;
};

// Parameters controlling the decoding process for a single transcription request.
struct DecoderParams {
    int32_t beam_size     = 1;
    float temperature     = 0.0f;
    int32_t max_tokens    = 0; // 0 = use config default
    std::string language;      // empty = auto-detect
    bool detect_language_only = false;
};

struct TextDecoderStreamState {
    DecoderParams params;
    std::string language;
    std::vector<float> pending_rows;
    std::vector<WordTiming> word_timings;
    std::string text;
    size_t emitted_word_count = 0;
    size_t frame_dim = 0;
    double language_sum = 0.0;
    double language_weighted = 0.0;
    size_t language_value_count = 0;
    bool finalized = false;
};

// Autoregressive text decoder for ASR.
//
// Consumes encoder hidden states and produces a text transcription.
//
// Thread-safety: thread-compatible (one thread at a time per instance).
class TextDecoder {
public:
    TextDecoder();
    ~TextDecoder();

    // Non-copyable, movable.
    TextDecoder(const TextDecoder &) = delete;
    TextDecoder &operator=(const TextDecoder &) = delete;
    TextDecoder(TextDecoder &&) noexcept;
    TextDecoder &operator=(TextDecoder &&) noexcept;

    // Load decoder weights described by the manifest using the given backend.
    Status load(const ModelManifest &manifest, BackendContext *backend);

    // Returns true after a successful load().
    bool is_loaded() const { return loaded_; }

    // Decode encoder output into a transcription result.
    //
    // encoder_output: flat vector of encoder hidden states [n_frames x encoder_dim].
    // params:         decoding parameters.
    //
    Result<ASRResult> decode(const std::vector<float> &encoder_output,
                              const DecoderParams &params) const;

    Status start_stream(const DecoderParams &params,
                        TextDecoderStreamState *out_state) const;

    Status append_stream_input(TextDecoderStreamState &state,
                               const std::vector<float> &decoder_input_chunk) const;

    Status finalize_stream(TextDecoderStreamState &state) const;

    Result<ASRResult> current_stream_result(const TextDecoderStreamState &state) const;

    const TextDecoderConfig &config() const { return config_; }

private:
    TextDecoderConfig config_;
    BackendContext *backend_ = nullptr;
    bool loaded_ = false;
};

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_ASR_TEXT_DECODER_H
