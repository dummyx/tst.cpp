#ifndef QWEN3_SPEECH_ASR_FORCED_ALIGNER_H
#define QWEN3_SPEECH_ASR_FORCED_ALIGNER_H

#include "qwen3_speech/aligner.h"
#include "qwen3_speech/model_manifest.h"
#include "qwen3_speech/backend.h"
#include "qwen3_speech/asr.h"

#include <cstdint>
#include <memory>

namespace qwen3_speech {

/// Concrete AlignerModel implementation.
///
/// Forced alignment is a separate model from the ASR model.
/// It takes audio + text and produces word-level timing information.
///
/// Thread-safety: thread-compatible (one thread at a time per instance).
class ForcedAlignerModel final : public AlignerModel {
public:
    ForcedAlignerModel() = default;
    ~ForcedAlignerModel() override = default;

    ForcedAlignerModel(const ForcedAlignerModel &) = delete;
    ForcedAlignerModel &operator=(const ForcedAlignerModel &) = delete;

    /// Load the forced aligner model from the manifest.
    Status load(const std::string &manifest_path, const BackendConfig &backend_config);

    // -- AlignerModel interface --
    const ModelManifest &manifest() const override;
    Result<AlignmentResult> align(const AudioBuffer &audio,
                                    const std::string &text,
                                    const AlignerParams &params) override;

    bool is_loaded() const { return loaded_; }

private:
    ModelManifest manifest_;
    bool loaded_ = false;
    BackendContext *backend_ctx_ = nullptr;
};

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_ASR_FORCED_ALIGNER_H
