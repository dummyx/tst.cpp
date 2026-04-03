#ifndef QWEN3_SPEECH_RUNTIME_BACKEND_SELECTOR_H
#define QWEN3_SPEECH_RUNTIME_BACKEND_SELECTOR_H

#include "qwen3_speech/backend.h"
#include "qwen3_speech/model_manifest.h"
#include "qwen3_speech/status.h"

namespace qwen3_speech {

// ---------------------------------------------------------------------------
// BackendSelector
//
// Higher-level helper that sits on top of BackendRegistry.  Given a
// BackendConfig and a ModelManifest it validates that the chosen backend can
// satisfy the model's requirements and returns the best BackendContext.
// ---------------------------------------------------------------------------

class BackendSelector {
public:
    // Construct a selector for a specific model and backend preferences.
    BackendSelector(const BackendConfig &config, const ModelManifest &manifest);

    // Select the best backend context.
    // Returns a non-owning pointer on success or a Status on failure.
    Result<BackendContext *> select() const;

    // Validate that a specific backend context can handle the manifest.
    // Returns Status::ok() when compatible, or a descriptive error otherwise.
    Status validate(const BackendContext *ctx) const;

private:
    const BackendConfig &config_;
    const ModelManifest &manifest_;

    // Check whether the manifest requires a specific backend format (e.g.
    // artifacts with backend_hint "ggml", "coreml", etc.) and whether the
    // candidate backend satisfies that requirement.
    bool backend_matches_artifacts(const BackendContext *ctx) const;

    // Map a backend_hint string from ModelArtifact to the corresponding
    // backend type enum.  Returns false if the hint is empty or unknown
    // (which is treated as "any backend may handle it").
    static bool hint_to_type(const std::string &hint,
                             qwen3_speech_backend_type_t &out_type);
};

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_RUNTIME_BACKEND_SELECTOR_H
