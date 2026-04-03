// Unit tests for backend selector compatibility and fallback behavior.

#include "qwen3_speech/backend.h"
#include "qwen3_speech/model_manifest.h"

#include "runtime/backend_selector.h"

#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace qwen3_speech;

static int g_pass = 0;
static int g_fail = 0;

#define ASSERT_TRUE(expr) do { \
    if (!(expr)) { \
        std::cerr << "FAIL: " << #expr << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        ++g_fail; \
        return; \
    } \
} while(0)

#define ASSERT_EQ(a, b) do { \
    if ((a) != (b)) { \
        std::cerr << "FAIL: " << #a << " != " << #b << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        ++g_fail; \
        return; \
    } \
} while(0)

#define ASSERT_OK(expr) do { \
    auto _status = (expr); \
    if (!_status.is_ok()) { \
        std::cerr << "FAIL: expected OK but got: " << _status.message() \
                  << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        ++g_fail; \
        return; \
    } \
} while(0)

#define TEST(name) \
    static void test_##name(); \
    static struct TestReg_##name { \
        TestReg_##name() { get_tests().push_back({#name, test_##name}); } \
    } test_reg_##name; \
    static void test_##name()

struct TestEntry {
    const char *name;
    void (*fn)();
};

static std::vector<TestEntry> &get_tests() {
    static std::vector<TestEntry> tests;
    return tests;
}

namespace {

class FakeBackendContext final : public BackendContext {
public:
    FakeBackendContext(qwen3_speech_backend_type_t type,
                       const char *name,
                       qwen3_speech_backend_caps_t caps)
        : type_(type), name_(name), caps_(caps) {}

    qwen3_speech_backend_type_t type() const override {
        return type_;
    }

    const char *name() const override {
        return name_;
    }

    qwen3_speech_backend_caps_t capabilities() const override {
        return caps_;
    }

private:
    qwen3_speech_backend_type_t type_;
    const char *name_;
    qwen3_speech_backend_caps_t caps_;
};

void ensure_test_backends_registered() {
    static bool registered = false;
    if (registered) {
        return;
    }

    auto &registry = BackendRegistry::instance();
    ASSERT_OK(registry.register_backend(
        QWEN3_SPEECH_BACKEND_GGML,
        std::make_unique<FakeBackendContext>(
            QWEN3_SPEECH_BACKEND_GGML,
            "fake-ggml",
            QWEN3_SPEECH_BCAP_CPU |
            QWEN3_SPEECH_BCAP_STREAMING_SUPPORTED |
            QWEN3_SPEECH_BCAP_BATCH_SUPPORTED)));
    ASSERT_OK(registry.register_backend(
        QWEN3_SPEECH_BACKEND_VULKAN,
        std::make_unique<FakeBackendContext>(
            QWEN3_SPEECH_BACKEND_VULKAN,
            "fake-vulkan",
            QWEN3_SPEECH_BCAP_VULKAN |
            QWEN3_SPEECH_BCAP_STREAMING_SUPPORTED |
            QWEN3_SPEECH_BCAP_BATCH_SUPPORTED)));

    registered = true;
}

ModelManifest make_manifest_with_artifact(const char *backend_hint,
                                          const char *format) {
    ModelManifest manifest;
    manifest.model_id = "selector-test";
    manifest.model_type = QWEN3_SPEECH_MODEL_TTS;
    manifest.capabilities = QWEN3_SPEECH_CAP_STREAMING_TTS;

    ModelArtifact artifact;
    artifact.logical_name = "transformer";
    artifact.filename = "model.gguf";
    artifact.backend_hint = backend_hint ? backend_hint : "";
    artifact.format = format ? format : "";
    manifest.artifacts.push_back(std::move(artifact));

    return manifest;
}

} // namespace

TEST(gguf_artifacts_accept_vulkan_backend) {
    ensure_test_backends_registered();

    auto manifest = make_manifest_with_artifact("ggml", "gguf");
    BackendConfig config;
    config.preference_order = {
        QWEN3_SPEECH_BACKEND_VULKAN,
        QWEN3_SPEECH_BACKEND_GGML,
    };

    BackendSelector selector(config, manifest);
    auto result = selector.select();
    ASSERT_TRUE(result.is_ok());
    ASSERT_EQ(result.value()->type(), QWEN3_SPEECH_BACKEND_VULKAN);
    ++g_pass;
}

TEST(vulkan_hint_rejects_plain_ggml_backend) {
    ensure_test_backends_registered();

    auto manifest = make_manifest_with_artifact("vulkan", "");
    BackendConfig config;
    BackendSelector selector(config, manifest);

    auto *ggml = BackendRegistry::instance().find(QWEN3_SPEECH_BACKEND_GGML);
    ASSERT_TRUE(ggml != nullptr);

    auto status = selector.validate(ggml);
    ASSERT_TRUE(!status.is_ok());
    ASSERT_EQ(status.code(), QWEN3_SPEECH_STATUS_NOT_SUPPORTED);

    auto selected = selector.select();
    ASSERT_TRUE(selected.is_ok());
    ASSERT_EQ(selected.value()->type(), QWEN3_SPEECH_BACKEND_VULKAN);
    ++g_pass;
}

TEST(cpu_request_resolves_to_ggml_without_fallback) {
    ensure_test_backends_registered();

    ModelManifest manifest;
    manifest.model_id = "cpu-alias-test";
    manifest.model_type = QWEN3_SPEECH_MODEL_TTS;

    BackendConfig config;
    config.preference_order = { QWEN3_SPEECH_BACKEND_CPU };
    config.allow_fallback = false;

    BackendSelector selector(config, manifest);
    auto result = selector.select();
    ASSERT_TRUE(result.is_ok());
    ASSERT_TRUE(result.value() != nullptr);
    ASSERT_EQ(result.value()->type(), QWEN3_SPEECH_BACKEND_GGML);
    ++g_pass;
}

int main() {
    std::cout << "Running " << get_tests().size() << " tests..." << std::endl;
    for (auto &test : get_tests()) {
        std::cout << "  " << test.name << " ... " << std::flush;
        g_fail = 0;
        test.fn();
        if (g_fail == 0) {
            std::cout << "OK" << std::endl;
        }
    }

    std::cout << "\nResults: " << g_pass << " passed, " << g_fail << " failed" << std::endl;
    return g_fail > 0 ? 1 : 0;
}
