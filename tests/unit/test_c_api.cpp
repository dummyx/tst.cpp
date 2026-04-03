// C API smoke tests.

#include "qwen3_speech/version.h"
#include "qwen3_speech/status.h"
#include "qwen3_speech/tts.h"
#include "qwen3_speech/asr.h"
#include "qwen3_speech/aligner.h"

#include <cstdio>
#include <cstring>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define ASSERT_TRUE(expr) do { \
    if (!(expr)) { \
        std::cerr << "FAIL: " << #expr << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        ++g_fail; return; \
    } \
} while(0)

#define ASSERT_EQ(a, b) do { \
    if ((a) != (b)) { \
        std::cerr << "FAIL: " << #a << " != " << #b << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        ++g_fail; return; \
    } \
} while(0)

#define TEST(name) \
    static void test_##name(); \
    static struct TestReg_##name { \
        TestReg_##name() { get_tests().push_back({#name, test_##name}); } \
    } test_reg_##name; \
    static void test_##name()

struct TestEntry { const char *name; void (*fn)(); };
static std::vector<TestEntry> &get_tests() {
    static std::vector<TestEntry> tests;
    return tests;
}

static std::string write_temp_manifest(const char *filename, const char *json) {
    const std::string path = std::string("/tmp/") + filename;
    std::ofstream out(path);
    out << json;
    out.close();
    return path;
}

static qwen3_speech_audio_buffer_t make_test_audio(int sample_rate, double duration_sec) {
    const size_t sample_count = static_cast<size_t>(sample_rate * duration_sec);
    static std::vector<float> samples;
    samples.resize(sample_count);
    for (size_t i = 0; i < sample_count; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(sample_rate);
        samples[i] = static_cast<float>(0.25 * std::sin(2.0 * 3.14159265358979323846 * 220.0 * t));
    }
    qwen3_speech_audio_buffer_t audio{};
    audio.data = samples.data();
    audio.sample_count = samples.size();
    audio.sample_rate = sample_rate;
    audio.channels = 1;
    return audio;
}

// --- Tests ---

TEST(version) {
    const char *v = qwen3_speech_version();
    ASSERT_TRUE(v != nullptr);
    ASSERT_TRUE(std::strcmp(v, "0.1.0") == 0);
    ++g_pass;
}

TEST(status_string) {
    ASSERT_TRUE(std::strcmp(qwen3_speech_status_string(QWEN3_SPEECH_STATUS_OK), "ok") == 0);
    ASSERT_TRUE(std::strcmp(qwen3_speech_status_string(QWEN3_SPEECH_STATUS_ERROR), "error") == 0);
    ASSERT_TRUE(std::strcmp(qwen3_speech_status_string(QWEN3_SPEECH_STATUS_CANCELLED), "cancelled") == 0);
    ++g_pass;
}

TEST(tts_default_params) {
    auto p = qwen3_speech_tts_default_params();
    ASSERT_EQ(p.struct_size, sizeof(p));
    ASSERT_TRUE(std::strcmp(p.language, "zh") == 0);
    ASSERT_EQ(p.temperature, 0.6f);
    ASSERT_EQ(p.top_p, 0.9f);
    ASSERT_EQ(p.top_k, 50);
    ASSERT_EQ(p.max_new_tokens, 2048);
    ASSERT_EQ(p.seed, -1);
    ASSERT_EQ(p.n_threads, 0);
    ASSERT_TRUE(p.speaker == nullptr);
    ASSERT_TRUE(p.instruction == nullptr);
    ++g_pass;
}

TEST(asr_default_params) {
    auto p = qwen3_speech_asr_default_params();
    ASSERT_EQ(p.struct_size, sizeof(p));
    ASSERT_TRUE(p.language == nullptr);
    ASSERT_EQ(p.beam_size, 1);
    ASSERT_EQ(p.temperature, 0.0f);
    ASSERT_EQ(p.detect_language, 0);
    ++g_pass;
}

TEST(backend_config_default) {
    auto cfg = qwen3_speech_backend_config_default();
    ASSERT_EQ(cfg.struct_size, sizeof(cfg));
    ASSERT_EQ(cfg.preferred_backend_count, 3u);
    ASSERT_EQ(cfg.preferred_backends[0], QWEN3_SPEECH_BACKEND_VULKAN);
    ASSERT_EQ(cfg.preferred_backends[1], QWEN3_SPEECH_BACKEND_GGML);
    ASSERT_EQ(cfg.preferred_backends[2], QWEN3_SPEECH_BACKEND_CPU);
    ASSERT_EQ(cfg.allow_fallback, 1);
    ++g_pass;
}

TEST(aligner_default_params) {
    auto p = qwen3_speech_aligner_default_params();
    ASSERT_EQ(p.struct_size, sizeof(p));
    ASSERT_TRUE(p.language == nullptr);
    ASSERT_EQ(p.n_threads, 0);
    ++g_pass;
}

TEST(tts_create_invalid_args) {
    qwen3_speech_status_t st = qwen3_speech_tts_model_create(nullptr, nullptr);
    ASSERT_EQ(st, QWEN3_SPEECH_STATUS_INVALID_ARGUMENT);
    ++g_pass;
}

TEST(asr_create_invalid_args) {
    qwen3_speech_status_t st = qwen3_speech_asr_model_create(nullptr, nullptr);
    ASSERT_EQ(st, QWEN3_SPEECH_STATUS_INVALID_ARGUMENT);
    ++g_pass;
}

TEST(aligner_create_invalid_args) {
    qwen3_speech_status_t st = qwen3_speech_aligner_model_create(nullptr, nullptr);
    ASSERT_EQ(st, QWEN3_SPEECH_STATUS_INVALID_ARGUMENT);
    ++g_pass;
}

TEST(tts_create_with_backend_config_invalid_backend) {
    auto cfg = qwen3_speech_backend_config_default();
    cfg.preferred_backend_count = 1;
    cfg.preferred_backends[0] = static_cast<qwen3_speech_backend_type_t>(999);
    qwen3_speech_tts_model_t model = nullptr;
    qwen3_speech_status_t st = qwen3_speech_tts_model_create_with_backend_config(
        "/tmp/does-not-matter.json", &cfg, &model);
    ASSERT_EQ(st, QWEN3_SPEECH_STATUS_INVALID_ARGUMENT);
    ++g_pass;
}

TEST(event_default) {
    auto e = qwen3_speech_event_default();
    ASSERT_EQ(e.struct_size, sizeof(e));
    ASSERT_EQ(e.type, QWEN3_SPEECH_EVENT_NONE);
    ASSERT_TRUE(e.audio_data == nullptr);
    ASSERT_EQ(e.audio_sample_count, 0u);
    ASSERT_TRUE(e.text == nullptr);
    ASSERT_EQ(e.progress, 0.0f);
    ASSERT_TRUE(e.message == nullptr);
    ++g_pass;
}

TEST(asr_result_default) {
    auto r = qwen3_speech_asr_result_default();
    ASSERT_EQ(r.struct_size, sizeof(r));
    ASSERT_TRUE(r.text == nullptr);
    ASSERT_TRUE(r.language == nullptr);
    ASSERT_TRUE(r.word_timings == nullptr);
    ASSERT_EQ(r.word_timing_count, 0u);
    ASSERT_EQ(r.timestamp_source, QWEN3_SPEECH_TS_NONE);
    ++g_pass;
}

TEST(tts_roundtrip) {
    const auto manifest_path = write_temp_manifest(
        "qwen3_tts_test_manifest.json",
        R"({
            "model_id": "test-tts",
            "model_type": "tts",
            "sample_rate": 24000,
            "capabilities": ["streaming_tts", "speaker_embedding_extract", "voice_clone"],
            "metadata": {
                "codes_per_frame": "8",
                "frame_rate": "50",
                "speaker_embedding_dim": "32"
            }
        })");

    qwen3_speech_tts_model_t model = nullptr;
    auto backend_cfg = qwen3_speech_backend_config_default();
    backend_cfg.preferred_backend_count = 1;
    backend_cfg.preferred_backends[0] = QWEN3_SPEECH_BACKEND_CPU;
    ASSERT_EQ(qwen3_speech_tts_model_create_with_backend_config(
                  manifest_path.c_str(), &backend_cfg, &model),
              QWEN3_SPEECH_STATUS_OK);
    ASSERT_TRUE(model != nullptr);
    ASSERT_TRUE((qwen3_speech_tts_model_capabilities(model) & QWEN3_SPEECH_CAP_STREAMING_TTS) != 0);

    auto params = qwen3_speech_tts_default_params();
    qwen3_speech_audio_buffer_t out_audio{};
    ASSERT_EQ(qwen3_speech_tts_synthesize(model, "hello from test", &params, &out_audio), QWEN3_SPEECH_STATUS_OK);
    ASSERT_TRUE(out_audio.data != nullptr);
    ASSERT_TRUE(out_audio.sample_count > 0);
    ASSERT_EQ(out_audio.sample_rate, 24000);

    auto reference_audio = make_test_audio(24000, 0.5);
    qwen3_speech_speaker_embed_t embed = nullptr;
    ASSERT_EQ(qwen3_speech_speaker_embed_create(model, &reference_audio, &embed), QWEN3_SPEECH_STATUS_OK);
    ASSERT_TRUE(embed != nullptr);
    qwen3_speech_speaker_embed_destroy(embed);
    qwen3_speech_tts_model_destroy(model);
    ++g_pass;
}

TEST(tts_streaming) {
    const auto manifest_path = write_temp_manifest(
        "qwen3_tts_stream_manifest.json",
        R"({
            "model_id": "test-tts-stream",
            "model_type": "tts",
            "sample_rate": 24000,
            "capabilities": ["streaming_tts"],
            "metadata": {
                "codes_per_frame": "8",
                "frame_rate": "40"
            }
        })");

    qwen3_speech_tts_model_t model = nullptr;
    ASSERT_EQ(qwen3_speech_tts_model_create(manifest_path.c_str(), &model), QWEN3_SPEECH_STATUS_OK);

    qwen3_speech_tts_stream_t stream = nullptr;
    auto params = qwen3_speech_tts_default_params();
    ASSERT_EQ(qwen3_speech_tts_stream_create(model, "stream this", &params, &stream), QWEN3_SPEECH_STATUS_OK);
    ASSERT_TRUE(stream != nullptr);

    bool saw_started = false;
    bool saw_chunk = false;
    bool saw_finished = false;
    for (int i = 0; i < 256 && !saw_finished; ++i) {
        auto event = qwen3_speech_event_default();
        auto status = qwen3_speech_tts_stream_pull_event(stream, &event);
        if (status == QWEN3_SPEECH_STATUS_END_OF_STREAM) {
            break;
        }
        ASSERT_EQ(status, QWEN3_SPEECH_STATUS_OK);
        if (event.type == QWEN3_SPEECH_EVENT_STARTED) saw_started = true;
        if (event.type == QWEN3_SPEECH_EVENT_AUDIO_CHUNK) saw_chunk = true;
        if (event.type == QWEN3_SPEECH_EVENT_FINISHED) saw_finished = true;
    }

    qwen3_speech_tts_stream_destroy(stream);
    qwen3_speech_tts_model_destroy(model);
    ASSERT_TRUE(saw_started);
    ASSERT_TRUE(saw_chunk);
    ASSERT_TRUE(saw_finished);
    ++g_pass;
}

TEST(asr_roundtrip) {
    const auto manifest_path = write_temp_manifest(
        "qwen3_asr_test_manifest.json",
        R"({
            "model_id": "test-asr",
            "model_type": "asr",
            "sample_rate": 16000,
            "capabilities": ["streaming_asr", "language_detection", "timestamps"],
            "metadata": {
                "n_mels": "80",
                "encoder_dim": "64",
                "decoder_dim": "64"
            }
        })");

    qwen3_speech_asr_model_t model = nullptr;
    auto backend_cfg = qwen3_speech_backend_config_default();
    backend_cfg.preferred_backend_count = 1;
    backend_cfg.preferred_backends[0] = QWEN3_SPEECH_BACKEND_CPU;
    ASSERT_EQ(qwen3_speech_asr_model_create_with_backend_config(
                  manifest_path.c_str(), &backend_cfg, &model),
              QWEN3_SPEECH_STATUS_OK);
    ASSERT_TRUE(model != nullptr);

    auto audio = make_test_audio(16000, 1.0);
    auto params = qwen3_speech_asr_default_params();
    auto result = qwen3_speech_asr_result_default();
    ASSERT_EQ(qwen3_speech_asr_transcribe(model, &audio, &params, &result), QWEN3_SPEECH_STATUS_OK);
    ASSERT_TRUE(result.language != nullptr);
    ASSERT_TRUE(result.text != nullptr);
    ASSERT_TRUE(std::strlen(result.text) > 0);
    ASSERT_TRUE(result.word_timing_count > 0);
    qwen3_speech_asr_result_free(&result);
    qwen3_speech_asr_model_destroy(model);
    ++g_pass;
}

TEST(asr_streaming) {
    const auto manifest_path = write_temp_manifest(
        "qwen3_asr_stream_manifest.json",
        R"({
            "model_id": "test-asr-stream",
            "model_type": "asr",
            "sample_rate": 16000,
            "capabilities": ["streaming_asr", "language_detection"],
            "metadata": {
                "n_mels": "80",
                "encoder_dim": "64",
                "decoder_dim": "64"
            }
        })");

    qwen3_speech_asr_model_t model = nullptr;
    ASSERT_EQ(qwen3_speech_asr_model_create(manifest_path.c_str(), &model), QWEN3_SPEECH_STATUS_OK);

    qwen3_speech_asr_stream_t stream = nullptr;
    auto params = qwen3_speech_asr_default_params();
    ASSERT_EQ(qwen3_speech_asr_stream_create(model, &params, &stream), QWEN3_SPEECH_STATUS_OK);

    auto audio = make_test_audio(16000, 1.2);
    const uint32_t first_chunk = static_cast<uint32_t>(audio.sample_count / 2U);
    ASSERT_EQ(qwen3_speech_asr_stream_push_audio(stream, audio.data, first_chunk),
              QWEN3_SPEECH_STATUS_OK);

    bool saw_started = false;
    bool saw_partial_before_flush = false;
    for (int i = 0; i < 128; ++i) {
        auto event = qwen3_speech_event_default();
        auto status = qwen3_speech_asr_stream_pull_event(stream, &event);
        if (status == QWEN3_SPEECH_STATUS_END_OF_STREAM) {
            break;
        }
        ASSERT_EQ(status, QWEN3_SPEECH_STATUS_OK);
        if (event.type == QWEN3_SPEECH_EVENT_STARTED) saw_started = true;
        if (event.type == QWEN3_SPEECH_EVENT_PARTIAL_RESULT) {
            saw_partial_before_flush = true;
            break;
        }
    }

    ASSERT_EQ(qwen3_speech_asr_stream_push_audio(stream,
                                                 audio.data + first_chunk,
                                                 static_cast<uint32_t>(audio.sample_count) - first_chunk),
              QWEN3_SPEECH_STATUS_OK);
    ASSERT_EQ(qwen3_speech_asr_stream_flush(stream), QWEN3_SPEECH_STATUS_OK);

    bool saw_partial = false;
    bool saw_final = false;
    bool saw_finished = false;
    for (int i = 0; i < 256 && !saw_finished; ++i) {
        auto event = qwen3_speech_event_default();
        auto status = qwen3_speech_asr_stream_pull_event(stream, &event);
        if (status == QWEN3_SPEECH_STATUS_END_OF_STREAM) {
            break;
        }
        ASSERT_EQ(status, QWEN3_SPEECH_STATUS_OK);
        if (event.type == QWEN3_SPEECH_EVENT_STARTED) saw_started = true;
        if (event.type == QWEN3_SPEECH_EVENT_PARTIAL_RESULT) saw_partial = true;
        if (event.type == QWEN3_SPEECH_EVENT_FINAL_RESULT) saw_final = true;
        if (event.type == QWEN3_SPEECH_EVENT_FINISHED) saw_finished = true;
    }

    qwen3_speech_asr_stream_destroy(stream);
    qwen3_speech_asr_model_destroy(model);
    ASSERT_TRUE(saw_started);
    ASSERT_TRUE(saw_partial_before_flush);
    ASSERT_TRUE(saw_partial || saw_final);
    ASSERT_TRUE(saw_final);
    ASSERT_TRUE(saw_finished);
    ++g_pass;
}

TEST(aligner_roundtrip) {
    const auto manifest_path = write_temp_manifest(
        "qwen3_aligner_test_manifest.json",
        R"({
            "model_id": "test-aligner",
            "model_type": "aligner",
            "sample_rate": 16000,
            "capabilities": ["forced_alignment"]
    })");

    qwen3_speech_aligner_model_t model = nullptr;
    auto backend_cfg = qwen3_speech_backend_config_default();
    backend_cfg.preferred_backend_count = 1;
    backend_cfg.preferred_backends[0] = QWEN3_SPEECH_BACKEND_CPU;
    ASSERT_EQ(qwen3_speech_aligner_model_create_with_backend_config(
                  manifest_path.c_str(), &backend_cfg, &model),
              QWEN3_SPEECH_STATUS_OK);

    auto audio = make_test_audio(16000, 0.9);
    auto params = qwen3_speech_aligner_default_params();
    qwen3_speech_alignment_result_t result{};
    ASSERT_EQ(qwen3_speech_aligner_align(model, &audio, "one two three", &params, &result),
              QWEN3_SPEECH_STATUS_OK);
    ASSERT_EQ(result.word_timing_count, 3u);
    ASSERT_TRUE(result.word_timings != nullptr);
    qwen3_speech_alignment_result_free(&result);
    qwen3_speech_aligner_model_destroy(model);
    ++g_pass;
}

int main() {
    std::cout << "Running " << get_tests().size() << " tests..." << std::endl;
    for (auto &t : get_tests()) {
        std::cout << "  " << t.name << " ... " << std::flush;
        g_fail = 0;
        t.fn();
        if (g_fail > 0) {
            // already printed
        } else {
            std::cout << "OK" << std::endl;
        }
    }
    std::cout << "\nResults: " << g_pass << " passed, " << g_fail << " failed" << std::endl;
    return g_fail > 0 ? 1 : 0;
}
