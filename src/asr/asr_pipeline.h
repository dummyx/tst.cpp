#ifndef QWEN3_SPEECH_ASR_ASR_PIPELINE_H
#define QWEN3_SPEECH_ASR_ASR_PIPELINE_H

#include "qwen3_speech/asr.h"
#include "qwen3_speech/model_manifest.h"
#include "qwen3_speech/backend.h"

#include "mel_spectrogram.h"
#include "audio_encoder.h"
#include "text_decoder.h"
#include "audio_injection.h"
#include "ref_impl/adapter.h"

#include <memory>
#include <string>

namespace qwen3_speech {

class ASRPipelineModel final : public ASRModel {
public:
    ASRPipelineModel();
    ~ASRPipelineModel() override;

    ASRPipelineModel(const ASRPipelineModel &) = delete;
    ASRPipelineModel &operator=(const ASRPipelineModel &) = delete;

    Status load(const std::string &manifest_path, const BackendConfig &backend_config);

    // -- ASRModel interface --
    const ModelManifest &manifest() const override;
    qwen3_speech_model_caps_t capabilities() const override;
    Result<ASRResult> transcribe(const AudioBuffer &audio,
                                  const ASRParams &params) override;

    bool is_loaded() const { return loaded_; }

    MelSpectrogram &mel_spectrogram() { return *mel_; }
    AudioEncoder &audio_encoder() { return encoder_; }
    TextDecoder &text_decoder() { return decoder_; }
    AudioInjection &audio_injection() { return injection_; }
    BackendContext *backend() { return backend_ctx_; }
    bool uses_reference_asr() const { return reference_asr_.is_loaded(); }

private:
    ModelManifest manifest_;
    qwen3_speech_model_caps_t capabilities_ = 0;
    bool loaded_ = false;

    std::unique_ptr<MelSpectrogram> mel_;
    AudioEncoder encoder_;
    TextDecoder decoder_;
    AudioInjection injection_;
    ReferenceAsrAdapter reference_asr_;

    BackendContext *backend_ctx_ = nullptr;
    std::string manifest_path_;
};

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_ASR_ASR_PIPELINE_H
