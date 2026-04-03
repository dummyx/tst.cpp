#if defined(QWEN3_SPEECH_GGML)

#include "common/logging.h"
#include "runtime/ggml/ggml_backend.h"

#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>

#if defined(QWEN3_SPEECH_METAL)
#include <ggml-metal.h>
#endif

#include <thread>

namespace qwen3_speech {

// ---------------------------------------------------------------------------
// GgmlBackendContext
// ---------------------------------------------------------------------------

GgmlBackendContext::GgmlBackendContext() = default;

GgmlBackendContext::~GgmlBackendContext() {
#if defined(QWEN3_SPEECH_METAL)
    if (metal_backend_) {
        ggml_backend_free(metal_backend_);
        metal_backend_ = nullptr;
    }
#endif
    if (cpu_backend_) {
        ggml_backend_free(cpu_backend_);
        cpu_backend_ = nullptr;
    }
}

// ---------------------------------------------------------------------------

qwen3_speech_backend_type_t GgmlBackendContext::type() const {
    return QWEN3_SPEECH_BACKEND_GGML;
}

const char *GgmlBackendContext::name() const {
    return "ggml";
}

qwen3_speech_backend_caps_t GgmlBackendContext::capabilities() const {
    return caps_;
}

// ---------------------------------------------------------------------------
// initialize
// ---------------------------------------------------------------------------

Status GgmlBackendContext::initialize(int32_t n_threads) {
    // Determine thread count: 0 means auto-detect.
    if (n_threads <= 0) {
        int hw = static_cast<int>(std::thread::hardware_concurrency());
        n_threads = (hw > 0) ? hw : 4;
    }

    // --- CPU backend ---
    cpu_backend_ = ggml_backend_cpu_init();
    if (!cpu_backend_) {
        return Status(QWEN3_SPEECH_STATUS_BACKEND_ERROR,
                      "failed to initialize ggml CPU backend");
    }

    // Base capabilities for the CPU backend.
    caps_ = QWEN3_SPEECH_BCAP_CPU
           | QWEN3_SPEECH_BCAP_MMAP_WEIGHTS
           | QWEN3_SPEECH_BCAP_STREAMING_SUPPORTED
           | QWEN3_SPEECH_BCAP_BATCH_SUPPORTED;

    // --- Metal backend (optional) ---
#if defined(QWEN3_SPEECH_METAL)
    metal_backend_ = ggml_backend_metal_init();
    if (metal_backend_) {
        caps_ |= QWEN3_SPEECH_BCAP_METAL;
    }
    // A failure to initialise Metal is non-fatal: we fall back to CPU only.
#endif

    return Status::ok();
}

// ---------------------------------------------------------------------------
// register_ggml_backend
// ---------------------------------------------------------------------------

Status register_ggml_backend(int32_t n_threads) {
    auto ctx = std::make_unique<GgmlBackendContext>();
    Status init_status = ctx->initialize(n_threads);
    if (!init_status.is_ok()) {
        return init_status;
    }

    return BackendRegistry::instance().register_backend(
        QWEN3_SPEECH_BACKEND_GGML, std::move(ctx));
}

Status register_compiled_ggml_backends(int32_t n_threads) {
    auto status = register_ggml_backend(n_threads);
    if (!status.is_ok()) {
        return status;
    }

#if defined(QWEN3_SPEECH_VULKAN)
    auto vulkan_status = register_ggml_vulkan_backend();
    if (!vulkan_status.is_ok()) {
        QWEN3_LOG_WARN("vulkan backend not registered: %s",
                       vulkan_status.message().c_str());
    }
#endif

    return Status::ok();
}

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_GGML
