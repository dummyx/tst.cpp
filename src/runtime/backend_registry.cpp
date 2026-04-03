#include "qwen3_speech/backend.h"
#include "common/logging.h"

#include <algorithm>
#include <mutex>
#include <utility>
#include <vector>

namespace qwen3_speech {

// ---------------------------------------------------------------------------
// BackendRegistry::Impl
// ---------------------------------------------------------------------------

struct BackendRegistry::Impl {
    mutable std::mutex mutex;
    std::vector<std::pair<qwen3_speech_backend_type_t,
                          std::unique_ptr<BackendContext>>> backends;
};

// ---------------------------------------------------------------------------
// Singleton
// ---------------------------------------------------------------------------

BackendRegistry &BackendRegistry::instance() {
    static BackendRegistry registry;
    return registry;
}

// ---------------------------------------------------------------------------
// register_backend
// ---------------------------------------------------------------------------

Status BackendRegistry::register_backend(qwen3_speech_backend_type_t type,
                                         std::unique_ptr<BackendContext> ctx) {
    if (!ctx) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "cannot register a null backend context");
    }

    if (!impl_) {
        impl_ = std::make_unique<Impl>();
    }

    std::lock_guard<std::mutex> lock(impl_->mutex);

    // Reject duplicate registration for the same backend type.
    for (const auto &entry : impl_->backends) {
        if (entry.first == type) {
            QWEN3_LOG_WARN("backend_registry: ignoring duplicate registration for backend type %d",
                           static_cast<int>(type));
            return Status::ok();
        }
    }

    impl_->backends.emplace_back(type, std::move(ctx));
    return Status::ok();
}

// ---------------------------------------------------------------------------
// find
// ---------------------------------------------------------------------------

BackendContext *BackendRegistry::find(qwen3_speech_backend_type_t type) const {
    if (!impl_) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);

    for (const auto &entry : impl_->backends) {
        if (entry.first == type) {
            return entry.second.get();
        }
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// available
// ---------------------------------------------------------------------------

std::vector<qwen3_speech_backend_type_t> BackendRegistry::available() const {
    if (!impl_) {
        return {};
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);

    std::vector<qwen3_speech_backend_type_t> result;
    result.reserve(impl_->backends.size());
    for (const auto &entry : impl_->backends) {
        result.push_back(entry.first);
    }
    return result;
}

// ---------------------------------------------------------------------------
// select
// ---------------------------------------------------------------------------

BackendContext *BackendRegistry::select(const BackendConfig &config) const {
    if (!impl_) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);

    // Walk the caller's preference order and return the first registered
    // backend that is available.
    auto matches_preference = [](qwen3_speech_backend_type_t actual,
                                 qwen3_speech_backend_type_t preferred) {
        if (actual == preferred) {
            return true;
        }
        return preferred == QWEN3_SPEECH_BACKEND_CPU &&
               actual == QWEN3_SPEECH_BACKEND_GGML;
    };

    for (auto preferred : config.preference_order) {
        for (const auto &entry : impl_->backends) {
            if (matches_preference(entry.first, preferred)) {
                return entry.second.get();
            }
        }
    }

    // If fallback is allowed and no preferred backend was found, return the
    // first registered backend (if any).
    if (config.allow_fallback && !impl_->backends.empty()) {
        return impl_->backends.front().second.get();
    }

    return nullptr;
}

} // namespace qwen3_speech
