#include "runtime/backend_selector.h"

#include <string>

namespace qwen3_speech {

namespace {

bool is_ggml_family_backend(qwen3_speech_backend_type_t type) {
    switch (type) {
    case QWEN3_SPEECH_BACKEND_CPU:
    case QWEN3_SPEECH_BACKEND_GGML:
    case QWEN3_SPEECH_BACKEND_METAL:
    case QWEN3_SPEECH_BACKEND_CUDA:
    case QWEN3_SPEECH_BACKEND_VULKAN:
        return true;
    default:
        return false;
    }
}

bool backend_type_satisfies(qwen3_speech_backend_type_t actual,
                            qwen3_speech_backend_type_t required) {
    if (actual == required) {
        return true;
    }

    // GGUF / ggml artifacts can execute on accelerator backends that share the
    // ggml runtime family even when the runtime chooses a more specific device.
    if (required == QWEN3_SPEECH_BACKEND_GGML &&
        is_ggml_family_backend(actual)) {
        return true;
    }

    // The in-tree CPU implementation is currently provided by the generic
    // GGML backend registration, so explicit CPU requests should still resolve
    // to that backend without requiring fallback.
    if (required == QWEN3_SPEECH_BACKEND_CPU &&
        actual == QWEN3_SPEECH_BACKEND_GGML) {
        return true;
    }

    return false;
}

} // namespace

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

BackendSelector::BackendSelector(const BackendConfig &config,
                                 const ModelManifest &manifest)
    : config_(config), manifest_(manifest) {}

// ---------------------------------------------------------------------------
// hint_to_type  --  map artifact backend_hint strings to enum values
// ---------------------------------------------------------------------------

bool BackendSelector::hint_to_type(const std::string &hint,
                                   qwen3_speech_backend_type_t &out_type) {
    if (hint.empty()) {
        return false;
    }
    if (hint == "ggml" || hint == "gguf") {
        out_type = QWEN3_SPEECH_BACKEND_GGML;
        return true;
    }
    if (hint == "metal") {
        out_type = QWEN3_SPEECH_BACKEND_METAL;
        return true;
    }
    if (hint == "coreml") {
        out_type = QWEN3_SPEECH_BACKEND_COREML;
        return true;
    }
    if (hint == "cuda") {
        out_type = QWEN3_SPEECH_BACKEND_CUDA;
        return true;
    }
    if (hint == "vulkan") {
        out_type = QWEN3_SPEECH_BACKEND_VULKAN;
        return true;
    }
    if (hint == "onnx") {
        out_type = QWEN3_SPEECH_BACKEND_ONNX;
        return true;
    }
    if (hint == "cpu") {
        out_type = QWEN3_SPEECH_BACKEND_CPU;
        return true;
    }
    return false; // unknown hint -- treat as "any backend"
}

// ---------------------------------------------------------------------------
// backend_matches_artifacts
// ---------------------------------------------------------------------------

bool BackendSelector::backend_matches_artifacts(
    const BackendContext *ctx) const {
    if (!ctx) {
        return false;
    }

    // If any artifact carries a backend_hint that maps to a known backend
    // type, check that *at least one* artifact matches the candidate.
    bool has_hint = false;
    bool any_match = false;

    for (const auto &artifact : manifest_.artifacts) {
        qwen3_speech_backend_type_t required_type{};
        if (hint_to_type(artifact.backend_hint, required_type)) {
            has_hint = true;
            if (backend_type_satisfies(ctx->type(), required_type)) {
                any_match = true;
                break;
            }
        }
        // Also accept format-based matching (e.g. format=="gguf" => GGML).
        if (hint_to_type(artifact.format, required_type)) {
            has_hint = true;
            if (backend_type_satisfies(ctx->type(), required_type)) {
                any_match = true;
                break;
            }
        }
    }

    // If no artifacts carry a recognizable hint/format, any backend is fine.
    if (!has_hint) {
        return true;
    }
    return any_match;
}

// ---------------------------------------------------------------------------
// validate
// ---------------------------------------------------------------------------

Status BackendSelector::validate(const BackendContext *ctx) const {
    if (!ctx) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "backend context is null");
    }

    // 1. Check artifact compatibility.
    if (!backend_matches_artifacts(ctx)) {
        return Status(QWEN3_SPEECH_STATUS_NOT_SUPPORTED,
                      std::string("backend '") + ctx->name() +
                          "' does not match any artifact in the model manifest");
    }

    // 2. If the model advertises streaming TTS, the backend must support
    //    streaming.
    if (manifest_.has_capability(QWEN3_SPEECH_CAP_STREAMING_TTS) &&
        !ctx->has_capability(QWEN3_SPEECH_BCAP_STREAMING_SUPPORTED)) {
        return Status(QWEN3_SPEECH_STATUS_CAPABILITY_MISSING,
                      std::string("backend '") + ctx->name() +
                          "' does not support streaming (required by model)");
    }

    // 3. If the model advertises batch inference, the backend must support it.
    if (manifest_.has_capability(QWEN3_SPEECH_CAP_BATCH_INFERENCE) &&
        !ctx->has_capability(QWEN3_SPEECH_BCAP_BATCH_SUPPORTED)) {
        return Status(QWEN3_SPEECH_STATUS_CAPABILITY_MISSING,
                      std::string("backend '") + ctx->name() +
                          "' does not support batch inference "
                          "(required by model)");
    }

    return Status::ok();
}

// ---------------------------------------------------------------------------
// select
// ---------------------------------------------------------------------------

Result<BackendContext *> BackendSelector::select() const {
    auto &registry = BackendRegistry::instance();

    // Walk the preference order and pick the first backend that passes
    // validation.
    for (auto preferred : config_.preference_order) {
        auto available = registry.available();
        for (auto actual : available) {
            if (!backend_type_satisfies(actual, preferred)) {
                continue;
            }
            BackendContext *ctx = registry.find(actual);
            if (!ctx) {
                continue;
            }
            Status st = validate(ctx);
            if (st.is_ok()) {
                return {ctx};
            }
        }
    }

    // Fallback: if allowed, try every registered backend in registration
    // order.
    if (config_.allow_fallback) {
        auto all = registry.available();
        for (auto type : all) {
            BackendContext *ctx = registry.find(type);
            if (!ctx) {
                continue;
            }
            Status st = validate(ctx);
            if (st.is_ok()) {
                return {ctx};
            }
        }
    }

    return Status(QWEN3_SPEECH_STATUS_NOT_FOUND,
                  "no suitable backend found for model '" +
                      manifest_.model_id + "'");
}

} // namespace qwen3_speech
