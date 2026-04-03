#ifndef QWEN3_SPEECH_TTS_TEXT_TOKENIZER_H
#define QWEN3_SPEECH_TTS_TEXT_TOKENIZER_H

#include "qwen3_speech/tokenizer.h"
#include <string>
#include <vector>
#include <unordered_map>

namespace qwen3_speech {

// ── BPE merge rule ──────────────────────────────────────────────────────────
struct BpeMerge {
    std::string left;
    std::string right;
};

// ── Qwen3 text tokenizer (BPE) ──────────────────────────────────────────────
//
// Implements byte-pair-encoding tokenization compatible with the Qwen2/Qwen3
// tokenizer format (tiktoken-style).  Loads vocabulary from a GGUF model file
// or from a standalone `tokenizer.json` / `tokenizer.model` file.
//
// The tokenizer uses the standard GPT-2 regex pre-tokenization pattern and
// the Qwen2 special-token list.
//
// Thread-safety: thread-compatible (one thread at a time per instance).
// Once loaded, encode/decode are safe for concurrent read-only access if the
// implementation does not mutate internal state during those calls.

class Qwen3TextTokenizer final : public TextTokenizer {
public:
    Qwen3TextTokenizer() = default;
    explicit Qwen3TextTokenizer(const std::string &model_path);
    ~Qwen3TextTokenizer() override = default;

    // Non-copyable, movable.
    Qwen3TextTokenizer(const Qwen3TextTokenizer &) = delete;
    Qwen3TextTokenizer &operator=(const Qwen3TextTokenizer &) = delete;
    Qwen3TextTokenizer(Qwen3TextTokenizer &&) = default;
    Qwen3TextTokenizer &operator=(Qwen3TextTokenizer &&) = default;

    // ── TextTokenizer interface ──────────────────────────────────────────
    Result<std::vector<int32_t>> encode(const std::string &text,
                                         const std::string &language = "") override;
    Result<std::string> decode(const int32_t *tokens, size_t count) override;
    int32_t vocab_size() const override;

    int32_t bos_token() const override;
    int32_t eos_token() const override;
    int32_t pad_token() const override;

    bool is_loaded() const { return loaded_; }

    // ── Additional special-token accessors ───────────────────────────────
    int32_t im_start_token() const { return im_start_id_; }
    int32_t im_end_token()   const { return im_end_id_; }

    // ── Chat-template helpers ────────────────────────────────────────────
    // Build the Qwen3 chat-formatted token sequence for a TTS request.
    // Produces: <|im_start|>system\nYou are a speech assistant.<|im_end|>\n
    //           <|im_start|>user\n{prompt}<|im_end|>\n
    //           <|im_start|>assistant\n
    Result<std::vector<int32_t>> encode_chat_prompt(
        const std::string &text,
        const std::string &language = "zh",
        const std::string &instruction = "");

private:
    // ── Loading ──────────────────────────────────────────────────────────
    Status load_from_directory(const std::string &dir_path);
    Status load_tokenizer_json(const std::string &path);
    Status load_tiktoken_model(const std::string &path);

    // ── BPE internals ────────────────────────────────────────────────────
    std::vector<std::string> pre_tokenize(const std::string &text) const;
    std::vector<std::string> bpe(const std::string &token) const;
    std::string byte_to_unicode() const;

    // ── State ────────────────────────────────────────────────────────────
    std::string model_path_;
    bool loaded_ = false;

    // Vocabulary: token-string → token-id
    std::unordered_map<std::string, int32_t> token_to_id_;
    // Reverse: token-id → token-string
    std::unordered_map<int32_t, std::string> id_to_token_;

    // BPE merge rules in priority order.
    std::vector<BpeMerge> merges_;
    // merge priority: (left,right) → index in merges_
    std::unordered_map<std::string, int32_t> merge_priority_;

    // Special token ids.
    int32_t vocab_size_    = 0;
    int32_t bos_token_id_  = 1;
    int32_t eos_token_id_  = 2;
    int32_t pad_token_id_  = 0;
    int32_t im_start_id_   = 151644;
    int32_t im_end_id_     = 151645;
};

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_TTS_TEXT_TOKENIZER_H
