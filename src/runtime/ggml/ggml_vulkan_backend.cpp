#if defined(QWEN3_SPEECH_GGML) && defined(QWEN3_SPEECH_VULKAN)

#include "common/logging.h"
#include "runtime/ggml/ggml_backend.h"

#include <ggml-backend.h>
#include <ggml-vulkan.h>

#include <memory>
#include <string>

namespace qwen3_speech {

class GgmlVulkanBackendContext final : public BackendContext {
public:
    GgmlVulkanBackendContext() = default;
    ~GgmlVulkanBackendContext() override {
        if (backend_) {
            ggml_backend_free(backend_);
            backend_ = nullptr;
        }
    }

    qwen3_speech_backend_type_t type() const override {
        return QWEN3_SPEECH_BACKEND_VULKAN;
    }

    const char *name() const override {
        return "vulkan";
    }

    qwen3_speech_backend_caps_t capabilities() const override {
        return caps_;
    }

    Status initialize(size_t device_index) {
        const int device_count = ggml_backend_vk_get_device_count();
        if (device_count <= 0) {
            return Status(QWEN3_SPEECH_STATUS_NOT_FOUND,
                          "no Vulkan ggml devices available");
        }

        if (device_index >= static_cast<size_t>(device_count)) {
            return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                          "requested Vulkan device index is out of range");
        }

        char description[256] = {0};
        ggml_backend_vk_get_device_description(static_cast<int>(device_index),
                                               description,
                                               sizeof(description));
        device_description_ = description[0] ? description : "unknown";

        backend_ = ggml_backend_vk_init(device_index);
        if (!backend_) {
            return Status(QWEN3_SPEECH_STATUS_BACKEND_ERROR,
                          "failed to initialize ggml Vulkan backend");
        }

        caps_ = QWEN3_SPEECH_BCAP_VULKAN
              | QWEN3_SPEECH_BCAP_GRAPH_SCHEDULER
              | QWEN3_SPEECH_BCAP_MMAP_WEIGHTS
              | QWEN3_SPEECH_BCAP_STREAMING_SUPPORTED
              | QWEN3_SPEECH_BCAP_BATCH_SUPPORTED;

        QWEN3_LOG_INFO("ggml_vulkan_backend: initialized device %zu (%s)",
                       device_index,
                       device_description_.c_str());
        return Status::ok();
    }

private:
    ggml_backend_t backend_ = nullptr;
    qwen3_speech_backend_caps_t caps_ = 0;
    std::string device_description_;
};

Status register_ggml_vulkan_backend(size_t device_index) {
    auto ctx = std::make_unique<GgmlVulkanBackendContext>();
    Status init_status = ctx->initialize(device_index);
    if (!init_status.is_ok()) {
        return init_status;
    }

    return BackendRegistry::instance().register_backend(
        QWEN3_SPEECH_BACKEND_VULKAN, std::move(ctx));
}

} // namespace qwen3_speech

#endif // defined(QWEN3_SPEECH_GGML) && defined(QWEN3_SPEECH_VULKAN)
