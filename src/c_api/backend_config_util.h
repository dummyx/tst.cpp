#ifndef QWEN3_SPEECH_C_API_BACKEND_CONFIG_UTIL_H
#define QWEN3_SPEECH_C_API_BACKEND_CONFIG_UTIL_H

#include "qwen3_speech/backend.h"
#include "qwen3_speech/status.h"

namespace qwen3_speech {

inline bool is_known_backend_type(qwen3_speech_backend_type_t type) {
    switch (type) {
    case QWEN3_SPEECH_BACKEND_CPU:
    case QWEN3_SPEECH_BACKEND_GGML:
    case QWEN3_SPEECH_BACKEND_METAL:
    case QWEN3_SPEECH_BACKEND_COREML:
    case QWEN3_SPEECH_BACKEND_CUDA:
    case QWEN3_SPEECH_BACKEND_VULKAN:
    case QWEN3_SPEECH_BACKEND_ONNX:
        return true;
    }
    return false;
}

inline Status build_backend_config(const qwen3_speech_backend_config_t *c_config,
                                   BackendConfig &out) {
    out = BackendConfig{};
    if (!c_config) {
        return Status::ok();
    }

    if (c_config->struct_size < sizeof(qwen3_speech_backend_config_t)) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "backend config struct_size is too small");
    }

    if (c_config->preferred_backend_count > QWEN3_SPEECH_BACKEND_PREFERENCE_MAX) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "preferred_backend_count exceeds fixed backend preference capacity");
    }

    if (c_config->preferred_backend_count > 0) {
        out.preference_order.clear();
        out.preference_order.reserve(c_config->preferred_backend_count);
        for (uint32_t i = 0; i < c_config->preferred_backend_count; ++i) {
            const auto type = c_config->preferred_backends[i];
            if (!is_known_backend_type(type)) {
                return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                              "backend config contains an unknown backend type");
            }
            out.preference_order.push_back(type);
        }
    }

    out.allow_fallback = c_config->allow_fallback != 0;
    return Status::ok();
}

} // namespace qwen3_speech

#endif /* QWEN3_SPEECH_C_API_BACKEND_CONFIG_UTIL_H */
