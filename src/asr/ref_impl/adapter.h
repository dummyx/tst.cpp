#ifndef QWEN3_SPEECH_ASR_REF_IMPL_ADAPTER_H
#define QWEN3_SPEECH_ASR_REF_IMPL_ADAPTER_H

#include "qwen3_speech/asr.h"
#include "qwen3_speech/backend.h"
#include "qwen3_speech/model_manifest.h"
#include "qwen3_speech/status.h"

#include <memory>
#include <string>

namespace qwen3_asr {
class Qwen3ASR;
}

namespace qwen3_speech {

class ReferenceAsrAdapter {
public:
    ReferenceAsrAdapter();
    ~ReferenceAsrAdapter();

    ReferenceAsrAdapter(const ReferenceAsrAdapter &) = delete;
    ReferenceAsrAdapter &operator=(const ReferenceAsrAdapter &) = delete;

    Status load(const ModelManifest &manifest,
                const std::string &manifest_path,
                const BackendConfig &backend_config);
    Result<ASRResult> transcribe(const AudioBuffer &audio, const ASRParams &params) const;

    bool is_loaded() const { return loaded_; }

private:
    static std::string resolve_model_path(const ModelManifest &manifest,
                                          const std::string &manifest_path);

    std::unique_ptr<qwen3_asr::Qwen3ASR> engine_;
    bool loaded_ = false;
    bool force_cpu_backend_ = false;
};

} // namespace qwen3_speech

#endif
