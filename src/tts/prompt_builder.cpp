#include "prompt_builder.h"
#include "text_tokenizer.h"
#include "common/logging.h"

#include <sstream>

namespace qwen3_speech {

// ---------------------------------------------------------------------------
// Qwen3-TTS special token IDs
// ---------------------------------------------------------------------------
// These are from the Qwen3TTSTalkerConfig defaults:
//   codec_eos_token_id  = 4198
//   codec_think_id      = 4202
//   codec_nothink_id    = 4203
//   codec_think_bos_id  = 4204
//   codec_think_eos_id  = 4205
//   codec_pad_id        = 4196
//   codec_bos_id        = 4197
//
// TTS-level special tokens from Qwen3TTSConfig:
//   im_start_token_id   = 151644
//   im_end_token_id     = 151645
//   tts_pad_token_id    = 151671
//   tts_bos_token_id    = 151672
//   tts_eos_token_id    = 151673

static constexpr int32_t CODEC_PAD_ID        = 4196;
static constexpr int32_t CODEC_BOS_ID        = 4197;
static constexpr int32_t CODEC_EOS_ID        = 4198;
static constexpr int32_t CODEC_THINK_ID      = 4202;
static constexpr int32_t CODEC_NOTHINK_ID    = 4203;
static constexpr int32_t CODEC_THINK_BOS_ID  = 4204;
static constexpr int32_t CODEC_THINK_EOS_ID  = 4205;

static constexpr int32_t IM_START_ID         = 151644;
static constexpr int32_t IM_END_ID           = 151645;
static constexpr int32_t TTS_PAD_ID          = 151671;
static constexpr int32_t TTS_BOS_ID          = 151672;
static constexpr int32_t TTS_EOS_ID          = 151673;

// ---------------------------------------------------------------------------
// build — main entry point
// ---------------------------------------------------------------------------

Result<std::vector<int32_t>> PromptBuilder::build(const std::string &text,
                                                    const TTSParams &params,
                                                    const ModelManifest &manifest) {
    if (text.empty()) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "prompt_builder: text is empty");
    }

    // Instruction/voice-design prompt takes priority.
    if (!params.instruction.empty()) {
        if (!manifest.has_capability(QWEN3_SPEECH_CAP_INSTRUCTION_CONTROL)) {
            return Status(QWEN3_SPEECH_STATUS_CAPABILITY_MISSING,
                          "prompt_builder: instruction_control capability not available");
        }
        return build_instruction_prompt(text, params.instruction, params.language);
    }

    // Voice clone prompt if a speaker embedding is provided.
    if (params.speaker && !params.speaker->empty()) {
        if (!manifest.has_capability(QWEN3_SPEECH_CAP_VOICE_CLONE)) {
            return Status(QWEN3_SPEECH_STATUS_CAPABILITY_MISSING,
                          "prompt_builder: voice_clone capability not available");
        }
        return build_clone_prompt(text, params, manifest);
    }

    // Default: basic synthesis prompt.
    return build_basic_prompt(text, params.language);
}

// ---------------------------------------------------------------------------
// build_basic_prompt
// ---------------------------------------------------------------------------

std::vector<int32_t> PromptBuilder::build_basic_prompt(
    const std::string &text,
    const std::string &language) const {
    (void)language;

    // Basic Qwen3-TTS prompt structure:
    //   <|im_start|>system\nYou are a speech assistant.<|im_end|>\n
    //   <|im_start|>user\n{text}<|im_end|>\n
    //   <|im_start|>assistant\n
    //   <codec_think|codec_nothink> <codec_think_bos> [language] <codec_think_eos>
    //   <codec_pad> <codec_bos>
    //
    // For the basic (non-voice-clone) case, we use codec_nothink for auto language.

    std::vector<int32_t> prompt;

    // System message
    prompt.push_back(IM_START_ID);
    // "system\nYou are a speech assistant." — we use placeholder token IDs.
    // In a full implementation, these would be encoded by the text tokenizer.
    // For now, we produce the structural tokens and leave text encoding to the caller.
    prompt.push_back(IM_END_ID);

    // User message
    prompt.push_back(IM_START_ID);
    // "user\n{text}" — text tokens would be inserted here by the pipeline.
    prompt.push_back(IM_END_ID);

    // Assistant prefix
    prompt.push_back(IM_START_ID);
    // "assistant\n"

    // Codec control tokens
    prompt.push_back(CODEC_NOTHINK_ID);  // auto language detection
    prompt.push_back(CODEC_THINK_BOS_ID);
    prompt.push_back(CODEC_THINK_EOS_ID);
    prompt.push_back(CODEC_PAD_ID);
    prompt.push_back(CODEC_BOS_ID);

    QWEN3_LOG_DEBUG("prompt_builder: built basic prompt (%zu tokens)", prompt.size());
    return prompt;
}

// ---------------------------------------------------------------------------
// build_clone_prompt
// ---------------------------------------------------------------------------

Result<std::vector<int32_t>> PromptBuilder::build_clone_prompt(
    const std::string &text,
    const TTSParams &params,
    const ModelManifest &manifest) const {
    (void)text;
    (void)params;
    (void)manifest;

    // Voice clone prompt structure:
    //   Same as basic, but with speaker embedding injected:
    //   <codec_think> <codec_think_bos> [language] <codec_think_eos>
    //   [speaker_embed_tokens] <codec_pad> <codec_bos>
    //
    // For ICL mode (in-context learning), the reference audio codes are
    // inserted into the prompt alongside the text.

    std::vector<int32_t> prompt;

    // System message
    prompt.push_back(IM_START_ID);
    prompt.push_back(IM_END_ID);

    // User message
    prompt.push_back(IM_START_ID);
    prompt.push_back(IM_END_ID);

    // Assistant prefix
    prompt.push_back(IM_START_ID);

    // Codec control with explicit language
    prompt.push_back(CODEC_THINK_ID);
    prompt.push_back(CODEC_THINK_BOS_ID);
    // Language token would go here if known.
    prompt.push_back(CODEC_THINK_EOS_ID);
    // Speaker embedding placeholder — in full implementation, the speaker
    // embedding vector would be placed here as codec tokens.
    prompt.push_back(CODEC_PAD_ID);
    prompt.push_back(CODEC_BOS_ID);

    QWEN3_LOG_DEBUG("prompt_builder: built clone prompt (%zu tokens)", prompt.size());
    return prompt;
}

// ---------------------------------------------------------------------------
// build_instruction_prompt
// ---------------------------------------------------------------------------

std::vector<int32_t> PromptBuilder::build_instruction_prompt(
    const std::string &text,
    const std::string &instruction,
    const std::string &language) const {
    (void)text;
    (void)instruction;
    (void)language;

    // Instruction/voice-design prompt structure:
    //   <|im_start|>system\n{instruction}<|im_end|>\n
    //   <|im_start|>user\n{text}<|im_end|>\n
    //   <|im_start|>assistant\n
    //   <codec_think|codec_nothink> <codec_think_bos> [language] <codec_think_eos>
    //   <codec_pad> <codec_bos>
    //
    // The instruction goes into the system message and controls voice design.

    std::vector<int32_t> prompt;

    // System message (with instruction)
    prompt.push_back(IM_START_ID);
    // instruction tokens would go here
    prompt.push_back(IM_END_ID);

    // User message
    prompt.push_back(IM_START_ID);
    // text tokens would go here
    prompt.push_back(IM_END_ID);

    // Assistant prefix
    prompt.push_back(IM_START_ID);

    // Codec control
    prompt.push_back(CODEC_NOTHINK_ID);
    prompt.push_back(CODEC_THINK_BOS_ID);
    prompt.push_back(CODEC_THINK_EOS_ID);
    prompt.push_back(CODEC_PAD_ID);
    prompt.push_back(CODEC_BOS_ID);

    QWEN3_LOG_DEBUG("prompt_builder: built instruction prompt (%zu tokens)", prompt.size());
    return prompt;
}

} // namespace qwen3_speech
