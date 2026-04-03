#ifndef QWEN3_SPEECH_TTS_PROMPT_BUILDER_H
#define QWEN3_SPEECH_TTS_PROMPT_BUILDER_H

#include "qwen3_speech/status.h"
#include "qwen3_speech/tts.h"
#include "qwen3_speech/model_manifest.h"

#include <cstdint>
#include <string>
#include <vector>

namespace qwen3_speech {

/// PromptBuilder constructs the token prompt for Qwen3-TTS variants.
///
/// Responsibilities:
///   - Role/control tokens
///   - Language selection
///   - Speaker embedding placement
///   - Transcript-conditioned clone prompt construction
///   - Instruction/voice-design prompt construction
///   - BOS/EOS/pad handling
///
/// Thread-safety: thread-compatible (one thread at a time per instance).
class PromptBuilder {
public:
    PromptBuilder() = default;
    ~PromptBuilder() = default;

    // Non-copyable, movable.
    PromptBuilder(const PromptBuilder &) = delete;
    PromptBuilder &operator=(const PromptBuilder &) = delete;
    PromptBuilder(PromptBuilder &&) = default;
    PromptBuilder &operator=(PromptBuilder &&) = default;

    /// Build the token prompt for a TTS synthesis request.
    ///
    /// text:       the text to synthesize
    /// params:     TTS parameters (language, speaker, instruction, etc.)
    /// manifest:   the model manifest (for capability checks)
    ///
    /// Returns the prompt token sequence ready for the transformer.
    Result<std::vector<int32_t>> build(const std::string &text,
                                        const TTSParams &params,
                                        const ModelManifest &manifest);

private:
    /// Build a basic (non-voice-clone) prompt.
    std::vector<int32_t> build_basic_prompt(const std::string &text,
                                             const std::string &language) const;

    /// Build a voice-clone prompt that includes transcript conditioning.
    Result<std::vector<int32_t>> build_clone_prompt(const std::string &text,
                                                     const TTSParams &params,
                                                     const ModelManifest &manifest) const;

    /// Build an instruction/voice-design prompt.
    std::vector<int32_t> build_instruction_prompt(const std::string &text,
                                                   const std::string &instruction,
                                                   const std::string &language) const;
};

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_TTS_PROMPT_BUILDER_H
