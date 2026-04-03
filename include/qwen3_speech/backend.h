#ifndef QWEN3_SPEECH_BACKEND_H
#define QWEN3_SPEECH_BACKEND_H

#include "status.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Backend capability flags */
typedef uint64_t qwen3_speech_backend_caps_t;

#define QWEN3_SPEECH_BCAP_CPU                  (1ULL << 0)
#define QWEN3_SPEECH_BCAP_METAL                (1ULL << 1)
#define QWEN3_SPEECH_BCAP_COREML               (1ULL << 2)
#define QWEN3_SPEECH_BCAP_CUDA                 (1ULL << 3)
#define QWEN3_SPEECH_BCAP_VULKAN               (1ULL << 4)
#define QWEN3_SPEECH_BCAP_ONNX                 (1ULL << 5)
#define QWEN3_SPEECH_BCAP_GRAPH_SCHEDULER      (1ULL << 6)
#define QWEN3_SPEECH_BCAP_MIXED_PRECISION      (1ULL << 7)
#define QWEN3_SPEECH_BCAP_MMAP_WEIGHTS         (1ULL << 8)
#define QWEN3_SPEECH_BCAP_STREAMING_SUPPORTED  (1ULL << 9)
#define QWEN3_SPEECH_BCAP_BATCH_SUPPORTED      (1ULL << 10)
#define QWEN3_SPEECH_BCAP_PARTIAL_RESULTS      (1ULL << 11)

typedef enum qwen3_speech_backend_type {
    QWEN3_SPEECH_BACKEND_CPU    = 0,
    QWEN3_SPEECH_BACKEND_GGML   = 1,
    QWEN3_SPEECH_BACKEND_METAL  = 2,
    QWEN3_SPEECH_BACKEND_COREML = 3,
    QWEN3_SPEECH_BACKEND_CUDA   = 4,
    QWEN3_SPEECH_BACKEND_VULKAN = 5,
    QWEN3_SPEECH_BACKEND_ONNX   = 6,
} qwen3_speech_backend_type_t;

#define QWEN3_SPEECH_BACKEND_PREFERENCE_MAX 8

typedef struct qwen3_speech_backend_config {
    uint32_t struct_size;
    uint32_t preferred_backend_count;
    qwen3_speech_backend_type_t preferred_backends[QWEN3_SPEECH_BACKEND_PREFERENCE_MAX];
    int allow_fallback;
} qwen3_speech_backend_config_t;

static inline qwen3_speech_backend_config_t
qwen3_speech_backend_config_default(void) {
    qwen3_speech_backend_config_t cfg;
    cfg.struct_size = sizeof(cfg);
    cfg.preferred_backend_count = 3;
    cfg.preferred_backends[0] = QWEN3_SPEECH_BACKEND_VULKAN;
    cfg.preferred_backends[1] = QWEN3_SPEECH_BACKEND_GGML;
    cfg.preferred_backends[2] = QWEN3_SPEECH_BACKEND_CPU;
    for (uint32_t i = 3; i < QWEN3_SPEECH_BACKEND_PREFERENCE_MAX; ++i) {
        cfg.preferred_backends[i] = QWEN3_SPEECH_BACKEND_CPU;
    }
    cfg.allow_fallback = 1;
    return cfg;
}

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#include <memory>
#include <string>
#include <vector>

namespace qwen3_speech {

struct BackendConfig {
    std::vector<qwen3_speech_backend_type_t> preference_order = {
        QWEN3_SPEECH_BACKEND_VULKAN,
        QWEN3_SPEECH_BACKEND_GGML,
        QWEN3_SPEECH_BACKEND_CPU,
    };
    bool allow_fallback = true;
    bool deterministic = false;
    bool low_memory = false;
    int32_t n_threads = 0; // 0 = auto
};

class BackendContext {
public:
    virtual ~BackendContext() = default;
    virtual qwen3_speech_backend_type_t type() const = 0;
    virtual const char *name() const = 0;
    virtual qwen3_speech_backend_caps_t capabilities() const = 0;

    bool has_capability(qwen3_speech_backend_caps_t cap) const {
        return (capabilities() & cap) != 0;
    }
};

class BackendRegistry {
public:
    static BackendRegistry &instance();

    Status register_backend(qwen3_speech_backend_type_t type,
                            std::unique_ptr<BackendContext> ctx);
    BackendContext *find(qwen3_speech_backend_type_t type) const;
    std::vector<qwen3_speech_backend_type_t> available() const;

    BackendContext *select(const BackendConfig &config) const;

private:
    BackendRegistry() = default;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qwen3_speech
#endif

#endif /* QWEN3_SPEECH_BACKEND_H */
