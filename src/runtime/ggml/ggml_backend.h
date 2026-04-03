#ifndef QWEN3_SPEECH_RUNTIME_GGML_BACKEND_H
#define QWEN3_SPEECH_RUNTIME_GGML_BACKEND_H

#include "qwen3_speech/backend.h"
#include "qwen3_speech/status.h"

#include <cstddef>

#if defined(QWEN3_SPEECH_GGML)

// Forward-declare ggml opaque types so we don't leak ggml headers into
// every translation unit that includes this internal header.
struct ggml_backend;
typedef struct ggml_backend *ggml_backend_t;

namespace qwen3_speech {

// ---------------------------------------------------------------------------
// GgmlBackendContext
//
// Wraps GGML CPU (and optionally Metal) backend initialization.
// Ownership: constructed via register_ggml_backend() and stored in the
//            BackendRegistry singleton.
// Thread safety: thread-compatible (one writer at a time for mutation;
//                concurrent reads are fine once fully initialized).
// ---------------------------------------------------------------------------

class GgmlBackendContext final : public BackendContext {
public:
    GgmlBackendContext();
    ~GgmlBackendContext() override;

    // Non-copyable, non-movable (singleton-owned via unique_ptr).
    GgmlBackendContext(const GgmlBackendContext &) = delete;
    GgmlBackendContext &operator=(const GgmlBackendContext &) = delete;

    qwen3_speech_backend_type_t type() const override;
    const char *name() const override;
    qwen3_speech_backend_caps_t capabilities() const override;

    // Initialize the GGML backends.  Called once after construction.
    // Returns Status::ok() on success.
    Status initialize(int32_t n_threads);

    // Access the underlying ggml CPU backend handle (may be null before
    // initialize() or after a failed init).
    ggml_backend_t cpu_backend() const { return cpu_backend_; }

#if defined(QWEN3_SPEECH_METAL)
    // Access the optional Metal backend handle.
    ggml_backend_t metal_backend() const { return metal_backend_; }
#endif

private:
    ggml_backend_t cpu_backend_ = nullptr;
    qwen3_speech_backend_caps_t caps_ = 0;

#if defined(QWEN3_SPEECH_METAL)
    ggml_backend_t metal_backend_ = nullptr;
#endif
};

// ---------------------------------------------------------------------------
// Register the GGML backend with BackendRegistry::instance().
// Should be called once during program startup / library initialization.
// ---------------------------------------------------------------------------

Status register_ggml_backend(int32_t n_threads = 0);

#if defined(QWEN3_SPEECH_VULKAN)
Status register_ggml_vulkan_backend(size_t device_index = 0);
#endif

// Register all compiled GGML-backed runtime contexts. CPU/GGML registration is
// required; accelerator registration degrades gracefully when unavailable.
Status register_compiled_ggml_backends(int32_t n_threads = 0);

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_GGML
#endif // QWEN3_SPEECH_RUNTIME_GGML_BACKEND_H
