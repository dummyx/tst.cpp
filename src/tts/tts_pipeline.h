#ifndef QWEN3_SPEECH_TTS_TTS_PIPELINE_H
#define QWEN3_SPEECH_TTS_TTS_PIPELINE_H

#include "qwen3_speech/tts.h"
#include "qwen3_speech/model_manifest.h"
#include "qwen3_speech/backend.h"

#include "text_tokenizer.h"
#include "speaker_encoder.h"
#include "transformer.h"
#include "vocoder.h"
#include "prompt_builder.h"

#include <memory>

namespace qwen3_speech {

/// Concrete TTSModel implementation that orchestrates the full TTS pipeline.
///
/// Pipeline stages:
///   1. Text tokenization
///   2. Prompt building (with optional speaker conditioning)
///   3. Transformer speech-code generation
///   4. Vocoder decode
///
/// Thread-safety: thread-compatible for concurrent session creation.
/// Loaded model weights are immutable after initialization.
class TTSPipelineModel final : public TTSModel {
public:
    TTSPipelineModel();
    ~TTSPipelineModel() override;

    TTSPipelineModel(const TTSPipelineModel &) = delete;
    TTSPipelineModel &operator=(const TTSPipelineModel &) = delete;

    /// Load all pipeline components from the model manifest.
    Status load(const std::string &manifest_path, const BackendConfig &backend_config);

    // -- TTSModel interface --
    const ModelManifest &manifest() const override;
    qwen3_speech_model_caps_t capabilities() const override;
    Result<AudioBuffer> synthesize(const std::string &text,
                                    const TTSParams &params) override;
    Result<SpeakerEmbedding> extract_speaker(const AudioBuffer &audio) override;

    bool is_loaded() const { return loaded_; }
    Result<std::vector<int32_t>> build_prompt_tokens(const std::string &text,
                                                     const TTSParams &params);
    TTSTransformer &transformer() { return transformer_; }
    Vocoder &vocoder() { return vocoder_; }

private:
    ModelManifest manifest_;
    qwen3_speech_model_caps_t capabilities_ = 0;
    bool loaded_ = false;

    Qwen3TextTokenizer tokenizer_;
    SpeakerEncoder speaker_encoder_;
    TTSTransformer transformer_;
    Vocoder vocoder_;
    PromptBuilder prompt_builder_;

    BackendContext *backend_ctx_ = nullptr;
};

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_TTS_TTS_PIPELINE_H
