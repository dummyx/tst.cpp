// Unit tests for model manifest loading and saving.

#include "qwen3_speech/model_manifest.h"
#include "qwen3_speech/status.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <iostream>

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
        std::cerr << "FAIL: " << #a << " == " << #b << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        ++g_fail; \
        return; \
    } \
} while(0)

#define ASSERT_OK(s) do { \
    if (!(s).is_ok()) { \
        std::cerr << "FAIL: expected OK but got: " << (s).message() << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        ++g_fail; \
        return; \
    } \
} while(0)

#define TEST(name) void name(); static struct name##_register { name##_register() { tests().push_back({#name, name}); } } name##_reg; void name()

using TestFn = void (*)();
struct TestEntry { const char *name; TestFn fn; };
static std::vector<TestEntry> &tests() {
    static std::vector<TestEntry> t;
    return t;
}

// ─── Manifest JSON parsing ─────────────────────────────────────────────────

TEST(test_manifest_parse_minimal) {
    const char *json = R"({
        "model_id": "test-tts",
        "model_type": "tts"
    })";

    auto result = ModelManifest::load_from_json(json);
    ASSERT_OK(result.status());
    auto &m = result.value();
    ASSERT_EQ(m.model_id, "test-tts");
    ASSERT_EQ(m.model_type, QWEN3_SPEECH_MODEL_TTS);
    ASSERT_EQ(m.sample_rate, 24000); // default
    ++g_pass;
}

TEST(test_manifest_parse_full) {
    const char *json = R"({
        "model_id": "qwen3-tts-v1",
        "model_type": "tts",
        "variant": "base",
        "precision": "q8_0",
        "sample_rate": 24000,
        "tensor_naming_version": 2,
        "conversion_tool": "convert.py",
        "conversion_commit": "abc123",
        "capabilities": ["voice_clone", "streaming_tts", "audio_tokenizer_decode"],
        "artifacts": [
            {
                "logical_name": "transformer",
                "filename": "model.q8_0.gguf",
                "format": "gguf",
                "backend_hint": "ggml"
            },
            {
                "logical_name": "vocoder",
                "filename": "vocoder.f16.gguf",
                "format": "gguf",
                "backend_hint": "ggml"
            }
        ],
        "metadata": {
            "n_layers": "32",
            "d_model": "2048"
        }
    })";

    auto result = ModelManifest::load_from_json(json);
    ASSERT_OK(result.status());
    auto &m = result.value();

    ASSERT_EQ(m.model_id, "qwen3-tts-v1");
    ASSERT_EQ(m.model_type, QWEN3_SPEECH_MODEL_TTS);
    ASSERT_EQ(m.variant, "base");
    ASSERT_EQ(m.precision, QWEN3_SPEECH_PRECISION_Q8_0);
    ASSERT_EQ(m.sample_rate, 24000);
    ASSERT_EQ(m.tensor_naming_version, 2u);
    ASSERT_EQ(m.conversion_tool, "convert.py");
    ASSERT_EQ(m.conversion_commit, "abc123");

    ASSERT_TRUE(m.has_capability(QWEN3_SPEECH_CAP_VOICE_CLONE));
    ASSERT_TRUE(m.has_capability(QWEN3_SPEECH_CAP_STREAMING_TTS));
    ASSERT_TRUE(m.has_capability(QWEN3_SPEECH_CAP_AUDIO_TOKENIZER_DECODE));
    ASSERT_TRUE(!m.has_capability(QWEN3_SPEECH_CAP_FORCED_ALIGNMENT));

    ASSERT_EQ(m.artifacts.size(), 2u);
    ASSERT_EQ(m.artifacts[0].logical_name, "transformer");
    ASSERT_EQ(m.artifacts[0].filename, "model.q8_0.gguf");
    ASSERT_EQ(m.artifacts[1].logical_name, "vocoder");

    ASSERT_EQ(m.metadata.at("n_layers"), "32");
    ASSERT_EQ(m.metadata.at("d_model"), "2048");

    ++g_pass;
}

TEST(test_manifest_parse_all_model_types) {
    const char *json_asr = R"({"model_id":"a","model_type":"asr"})";
    const char *json_aligner = R"({"model_id":"b","model_type":"aligner"})";
    const char *json_at = R"({"model_id":"c","model_type":"audio_tokenizer"})";

    auto r1 = ModelManifest::load_from_json(json_asr);
    ASSERT_OK(r1.status());
    ASSERT_EQ(r1.value().model_type, QWEN3_SPEECH_MODEL_ASR);

    auto r2 = ModelManifest::load_from_json(json_aligner);
    ASSERT_OK(r2.status());
    ASSERT_EQ(r2.value().model_type, QWEN3_SPEECH_MODEL_ALIGNER);

    auto r3 = ModelManifest::load_from_json(json_at);
    ASSERT_OK(r3.status());
    ASSERT_EQ(r3.value().model_type, QWEN3_SPEECH_MODEL_AUDIO_TOKENIZER);

    ++g_pass;
}

TEST(test_manifest_parse_all_precisions) {
    const char *precisions[] = {"f32", "f16", "q8_0", "q4_0", "q4_1"};
    qwen3_speech_precision_t expected[] = {
        QWEN3_SPEECH_PRECISION_F32,
        QWEN3_SPEECH_PRECISION_F16,
        QWEN3_SPEECH_PRECISION_Q8_0,
        QWEN3_SPEECH_PRECISION_Q4_0,
        QWEN3_SPEECH_PRECISION_Q4_1
    };

    for (int i = 0; i < 5; ++i) {
        std::string json = std::string(R"({"model_id":"p","precision":")") + precisions[i] + R"("})";
        auto result = ModelManifest::load_from_json(json);
        ASSERT_OK(result.status());
        ASSERT_EQ(result.value().precision, expected[i]);
    }
    ++g_pass;
}

TEST(test_manifest_roundtrip) {
    const char *json = R"({
        "model_id": "roundtrip-test",
        "model_type": "asr",
        "variant": "large",
        "precision": "f16",
        "sample_rate": 16000,
        "tensor_naming_version": 1,
        "conversion_tool": "convert.py",
        "conversion_commit": "deadbeef",
        "capabilities": ["streaming_asr", "language_detection"],
        "artifacts": [],
        "metadata": {}
    })";

    auto r1 = ModelManifest::load_from_json(json);
    ASSERT_OK(r1.status());

    // Save to a temp file.
    const char *tmp_path = "/tmp/qwen3_manifest_test.json";
    auto save_status = r1.value().save_to_file(tmp_path);
    ASSERT_OK(save_status);

    // Load back.
    auto r2 = ModelManifest::load_from_file(tmp_path);
    ASSERT_OK(r2.status());

    auto &m = r2.value();
    ASSERT_EQ(m.model_id, "roundtrip-test");
    ASSERT_EQ(m.model_type, QWEN3_SPEECH_MODEL_ASR);
    ASSERT_EQ(m.variant, "large");
    ASSERT_EQ(m.precision, QWEN3_SPEECH_PRECISION_F16);
    ASSERT_EQ(m.sample_rate, 16000);
    ASSERT_TRUE(m.has_capability(QWEN3_SPEECH_CAP_STREAMING_ASR));
    ASSERT_TRUE(m.has_capability(QWEN3_SPEECH_CAP_LANGUAGE_DETECTION));

    std::remove(tmp_path);
    ++g_pass;
}

TEST(test_manifest_invalid_json) {
    auto r = ModelManifest::load_from_json("not json");
    ASSERT_TRUE(!r.is_ok());
    ++g_pass;
}

TEST(test_manifest_empty_object) {
    auto r = ModelManifest::load_from_json("{}");
    ASSERT_OK(r.status());
    ASSERT_EQ(r.value().model_id, "");
    ++g_pass;
}

// ─── Status ─────────────────────────────────────────────────────────────────

TEST(test_status_ok) {
    Status s;
    ASSERT_TRUE(s.is_ok());
    ASSERT_TRUE(static_cast<bool>(s));
    ASSERT_EQ(s.code(), QWEN3_SPEECH_STATUS_OK);
    ++g_pass;
}

TEST(test_status_error) {
    Status s(QWEN3_SPEECH_STATUS_NOT_SUPPORTED, "test error");
    ASSERT_TRUE(!s.is_ok());
    ASSERT_EQ(s.code(), QWEN3_SPEECH_STATUS_NOT_SUPPORTED);
    ASSERT_EQ(s.message(), "test error");
    ++g_pass;
}

TEST(test_result_ok) {
    Result<int> r(42);
    ASSERT_TRUE(r.is_ok());
    ASSERT_EQ(r.value(), 42);
    ++g_pass;
}

TEST(test_result_error) {
    Result<int> r(Status(QWEN3_SPEECH_STATUS_ERROR, "fail"));
    ASSERT_TRUE(!r.is_ok());
    ++g_pass;
}

// ─── Main ───────────────────────────────────────────────────────────────────

int main() {
    std::cout << "Running " << tests().size() << " tests..." << std::endl;
    for (auto &t : tests()) {
        std::cout << "  " << t.name << " ... ";
        t.fn();
        if (g_fail > 0) {
            // Already printed failure info
        } else {
            std::cout << "OK" << std::endl;
        }
    }

    std::cout << "\nResults: " << g_pass << " passed, " << g_fail << " failed" << std::endl;
    return g_fail > 0 ? 1 : 0;
}
