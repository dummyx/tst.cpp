// Integration tests: TTS -> ASR roundtrip.
//
// These tests exercise the full pipeline: synthesize text with TTS, then
// transcribe the resulting audio with ASR. The ASR side has a real GGUF
// inference path (src/asr/ref_impl/) that activates when the manifest
// points to a valid GGUF file. TTS currently uses deterministic fallback
// stubs. Without GGUF model files on disk, both sides use fallback paths
// and the tests validate structural correctness — API contracts, event
// sequences, sample rate handling, and data flow.

#include "qwen3_speech/status.h"
#include "qwen3_speech/tts.h"
#include "qwen3_speech/asr.h"
#include "qwen3_speech/aligner.h"
#include "qwen3_speech/stream.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

// ── Test framework (same macros as unit tests) ─────────────────────────────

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

#define ASSERT_GE(a, b) do { \
    if ((a) < (b)) { \
        std::cerr << "FAIL: " << #a << " < " << #b << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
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

// ── Helpers ────────────────────────────────────────────────────────────────

static std::string write_temp_manifest(const char *filename, const char *json) {
    const std::string path = std::string("/tmp/") + filename;
    std::ofstream out(path);
    out << json;
    out.close();
    return path;
}

static qwen3_speech_backend_config_t cpu_backend_config() {
    auto cfg = qwen3_speech_backend_config_default();
    cfg.preferred_backend_count = 1;
    cfg.preferred_backends[0] = QWEN3_SPEECH_BACKEND_CPU;
    return cfg;
}

// TTS manifest: 24 kHz output.
static const char *k_tts_manifest_json = R"({
    "model_id": "roundtrip-tts",
    "model_type": "tts",
    "sample_rate": 24000,
    "capabilities": ["streaming_tts", "speaker_embedding_extract", "voice_clone"],
    "metadata": {
        "codes_per_frame": "8",
        "frame_rate": "50",
        "speaker_embedding_dim": "32"
    }
})";

// ASR manifest: 16 kHz input.
static const char *k_asr_manifest_json = R"({
    "model_id": "roundtrip-asr",
    "model_type": "asr",
    "sample_rate": 16000,
    "capabilities": ["streaming_asr", "language_detection", "timestamps"],
    "metadata": {
        "n_mels": "80",
        "encoder_dim": "64",
        "decoder_dim": "64"
    }
})";

// Aligner manifest: 16 kHz input.
static const char *k_aligner_manifest_json = R"({
    "model_id": "roundtrip-aligner",
    "model_type": "aligner",
    "sample_rate": 16000,
    "capabilities": ["forced_alignment"]
})";

// Collect all audio chunks from a TTS stream into a flat buffer.
static bool collect_tts_stream_audio(qwen3_speech_tts_stream_t stream,
                                     std::vector<float> &out_samples,
                                     int32_t &out_sample_rate) {
    out_samples.clear();
    out_sample_rate = 0;
    bool saw_started = false;
    bool saw_finished = false;

    for (int i = 0; i < 4096 && !saw_finished; ++i) {
        auto event = qwen3_speech_event_default();
        auto status = qwen3_speech_tts_stream_pull_event(stream, &event);
        if (status == QWEN3_SPEECH_STATUS_END_OF_STREAM) {
            break;
        }
        if (status != QWEN3_SPEECH_STATUS_OK) {
            return false;
        }
        switch (event.type) {
            case QWEN3_SPEECH_EVENT_STARTED:
                saw_started = true;
                break;
            case QWEN3_SPEECH_EVENT_AUDIO_CHUNK:
                if (event.audio_data && event.audio_sample_count > 0) {
                    out_samples.insert(out_samples.end(),
                                       event.audio_data,
                                       event.audio_data + event.audio_sample_count);
                }
                break;
            case QWEN3_SPEECH_EVENT_FINISHED:
                saw_finished = true;
                break;
            default:
                break;
        }
    }
    return saw_started && saw_finished;
}

// Drain all events from an ASR stream after flush, collecting text results.
static bool drain_asr_stream(qwen3_speech_asr_stream_t stream,
                              std::string &out_partial,
                              std::string &out_final) {
    out_partial.clear();
    out_final.clear();
    bool saw_final = false;
    bool saw_finished = false;

    for (int i = 0; i < 4096 && !saw_finished; ++i) {
        auto event = qwen3_speech_event_default();
        auto status = qwen3_speech_asr_stream_pull_event(stream, &event);
        if (status == QWEN3_SPEECH_STATUS_END_OF_STREAM) {
            break;
        }
        if (status != QWEN3_SPEECH_STATUS_OK) {
            return false;
        }
        switch (event.type) {
            case QWEN3_SPEECH_EVENT_PARTIAL_RESULT:
                if (event.text) {
                    out_partial = event.text;
                }
                break;
            case QWEN3_SPEECH_EVENT_FINAL_RESULT:
                if (event.text) {
                    out_final = event.text;
                }
                saw_final = true;
                break;
            case QWEN3_SPEECH_EVENT_FINISHED:
                saw_finished = true;
                break;
            default:
                break;
        }
    }
    return saw_finished;
}

// ── Tests ──────────────────────────────────────────────────────────────────

// Offline TTS -> offline ASR roundtrip.
TEST(offline_tts_to_offline_asr) {
    auto tts_path = write_temp_manifest("rt_tts_offline.json", k_tts_manifest_json);
    auto asr_path = write_temp_manifest("rt_asr_offline.json", k_asr_manifest_json);
    auto backend_cfg = cpu_backend_config();

    // Create TTS model and synthesize.
    qwen3_speech_tts_model_t tts_model = nullptr;
    ASSERT_EQ(qwen3_speech_tts_model_create_with_backend_config(
                  tts_path.c_str(), &backend_cfg, &tts_model),
              QWEN3_SPEECH_STATUS_OK);

    auto tts_params = qwen3_speech_tts_default_params();
    tts_params.language = "zh";
    qwen3_speech_audio_buffer_t tts_audio{};
    ASSERT_EQ(qwen3_speech_tts_synthesize(tts_model, "hello world", &tts_params, &tts_audio),
              QWEN3_SPEECH_STATUS_OK);
    ASSERT_TRUE(tts_audio.data != nullptr);
    ASSERT_TRUE(tts_audio.sample_count > 0);
    ASSERT_EQ(tts_audio.sample_rate, 24000);

    // Feed TTS output directly to ASR (note: sample rates differ, but the
    // ASR pipeline handles resampling or the fallback path accepts any rate).
    qwen3_speech_asr_model_t asr_model = nullptr;
    ASSERT_EQ(qwen3_speech_asr_model_create_with_backend_config(
                  asr_path.c_str(), &backend_cfg, &asr_model),
              QWEN3_SPEECH_STATUS_OK);

    // Wrap TTS output as an audio buffer for ASR.
    qwen3_speech_audio_buffer_t asr_input{};
    asr_input.data = tts_audio.data;
    asr_input.sample_count = tts_audio.sample_count;
    asr_input.sample_rate = tts_audio.sample_rate;
    asr_input.channels = tts_audio.channels;

    auto asr_params = qwen3_speech_asr_default_params();
    auto asr_result = qwen3_speech_asr_result_default();
    ASSERT_EQ(qwen3_speech_asr_transcribe(asr_model, &asr_input, &asr_params, &asr_result),
              QWEN3_SPEECH_STATUS_OK);
    ASSERT_TRUE(asr_result.text != nullptr);
    ASSERT_TRUE(std::strlen(asr_result.text) > 0);
    ASSERT_TRUE(asr_result.language != nullptr);

    qwen3_speech_asr_result_free(&asr_result);
    qwen3_speech_asr_model_destroy(asr_model);
    qwen3_speech_tts_model_destroy(tts_model);
    ++g_pass;
}

// Streaming TTS -> offline ASR roundtrip.
// Collect audio chunks from TTS stream, then feed the assembled buffer to offline ASR.
TEST(streaming_tts_to_offline_asr) {
    auto tts_path = write_temp_manifest("rt_tts_stream.json", k_tts_manifest_json);
    auto asr_path = write_temp_manifest("rt_asr_stream_recv.json", k_asr_manifest_json);
    auto backend_cfg = cpu_backend_config();

    qwen3_speech_tts_model_t tts_model = nullptr;
    ASSERT_EQ(qwen3_speech_tts_model_create_with_backend_config(
                  tts_path.c_str(), &backend_cfg, &tts_model),
              QWEN3_SPEECH_STATUS_OK);

    qwen3_speech_tts_stream_t tts_stream = nullptr;
    auto tts_params = qwen3_speech_tts_default_params();
    ASSERT_EQ(qwen3_speech_tts_stream_create(tts_model, "streaming roundtrip test", &tts_params, &tts_stream),
              QWEN3_SPEECH_STATUS_OK);

    std::vector<float> collected_audio;
    int32_t collected_rate = 0;
    ASSERT_TRUE(collect_tts_stream_audio(tts_stream, collected_audio, collected_rate));
    ASSERT_TRUE(collected_audio.size() > 0);

    qwen3_speech_tts_stream_destroy(tts_stream);

    // Feed collected audio to offline ASR.
    qwen3_speech_asr_model_t asr_model = nullptr;
    ASSERT_EQ(qwen3_speech_asr_model_create_with_backend_config(
                  asr_path.c_str(), &backend_cfg, &asr_model),
              QWEN3_SPEECH_STATUS_OK);

    qwen3_speech_audio_buffer_t asr_input{};
    asr_input.data = collected_audio.data();
    asr_input.sample_count = collected_audio.size();
    asr_input.sample_rate = 24000; // TTS output rate
    asr_input.channels = 1;

    auto asr_params = qwen3_speech_asr_default_params();
    auto asr_result = qwen3_speech_asr_result_default();
    ASSERT_EQ(qwen3_speech_asr_transcribe(asr_model, &asr_input, &asr_params, &asr_result),
              QWEN3_SPEECH_STATUS_OK);
    ASSERT_TRUE(asr_result.text != nullptr);
    ASSERT_TRUE(std::strlen(asr_result.text) > 0);

    qwen3_speech_asr_result_free(&asr_result);
    qwen3_speech_asr_model_destroy(asr_model);
    qwen3_speech_tts_model_destroy(tts_model);
    ++g_pass;
}

// Offline TTS -> streaming ASR roundtrip.
// Synthesize offline, then push audio in chunks to a streaming ASR session.
TEST(offline_tts_to_streaming_asr) {
    auto tts_path = write_temp_manifest("rt_tts_to_stream_asr.json", k_tts_manifest_json);
    auto asr_path = write_temp_manifest("rt_asr_streaming.json", k_asr_manifest_json);
    auto backend_cfg = cpu_backend_config();

    // Synthesize offline.
    qwen3_speech_tts_model_t tts_model = nullptr;
    ASSERT_EQ(qwen3_speech_tts_model_create_with_backend_config(
                  tts_path.c_str(), &backend_cfg, &tts_model),
              QWEN3_SPEECH_STATUS_OK);

    auto tts_params = qwen3_speech_tts_default_params();
    qwen3_speech_audio_buffer_t tts_audio{};
    ASSERT_EQ(qwen3_speech_tts_synthesize(tts_model, "streaming asr test", &tts_params, &tts_audio),
              QWEN3_SPEECH_STATUS_OK);
    ASSERT_TRUE(tts_audio.sample_count > 0);

    // Create streaming ASR session and push audio in chunks.
    qwen3_speech_asr_model_t asr_model = nullptr;
    ASSERT_EQ(qwen3_speech_asr_model_create_with_backend_config(
                  asr_path.c_str(), &backend_cfg, &asr_model),
              QWEN3_SPEECH_STATUS_OK);

    qwen3_speech_asr_stream_t asr_stream = nullptr;
    auto asr_params = qwen3_speech_asr_default_params();
    ASSERT_EQ(qwen3_speech_asr_stream_create(asr_model, &asr_params, &asr_stream),
              QWEN3_SPEECH_STATUS_OK);

    // Push audio in ~0.5s chunks.
    const uint32_t chunk_size = 12000; // 0.5s at 24kHz
    const uint32_t total = static_cast<uint32_t>(tts_audio.sample_count);
    uint32_t offset = 0;
    while (offset < total) {
        uint32_t n = std::min(chunk_size, total - offset);
        ASSERT_EQ(qwen3_speech_asr_stream_push_audio(asr_stream, tts_audio.data + offset, n),
                  QWEN3_SPEECH_STATUS_OK);
        offset += n;
    }

    ASSERT_EQ(qwen3_speech_asr_stream_flush(asr_stream), QWEN3_SPEECH_STATUS_OK);

    // Drain events.
    std::string partial_text, final_text;
    ASSERT_TRUE(drain_asr_stream(asr_stream, partial_text, final_text));
    ASSERT_TRUE(final_text.size() > 0);

    qwen3_speech_asr_stream_destroy(asr_stream);
    qwen3_speech_asr_model_destroy(asr_model);
    qwen3_speech_tts_model_destroy(tts_model);
    ++g_pass;
}

// Streaming TTS -> streaming ASR roundtrip.
// Pull audio chunks from TTS stream and push each directly to ASR stream.
TEST(streaming_tts_to_streaming_asr) {
    auto tts_path = write_temp_manifest("rt_tts_full_stream.json", k_tts_manifest_json);
    auto asr_path = write_temp_manifest("rt_asr_full_stream.json", k_asr_manifest_json);
    auto backend_cfg = cpu_backend_config();

    qwen3_speech_tts_model_t tts_model = nullptr;
    ASSERT_EQ(qwen3_speech_tts_model_create_with_backend_config(
                  tts_path.c_str(), &backend_cfg, &tts_model),
              QWEN3_SPEECH_STATUS_OK);

    qwen3_speech_asr_model_t asr_model = nullptr;
    ASSERT_EQ(qwen3_speech_asr_model_create_with_backend_config(
                  asr_path.c_str(), &backend_cfg, &asr_model),
              QWEN3_SPEECH_STATUS_OK);

    // Create both streams.
    qwen3_speech_tts_stream_t tts_stream = nullptr;
    auto tts_params = qwen3_speech_tts_default_params();
    ASSERT_EQ(qwen3_speech_tts_stream_create(tts_model, "full streaming test", &tts_params, &tts_stream),
              QWEN3_SPEECH_STATUS_OK);

    qwen3_speech_asr_stream_t asr_stream = nullptr;
    auto asr_params = qwen3_speech_asr_default_params();
    ASSERT_EQ(qwen3_speech_asr_stream_create(asr_model, &asr_params, &asr_stream),
              QWEN3_SPEECH_STATUS_OK);

    // Pull TTS events, forward audio chunks directly to ASR stream.
    size_t total_samples_forwarded = 0;
    bool tts_finished = false;
    for (int i = 0; i < 4096 && !tts_finished; ++i) {
        auto event = qwen3_speech_event_default();
        auto status = qwen3_speech_tts_stream_pull_event(tts_stream, &event);
        if (status == QWEN3_SPEECH_STATUS_END_OF_STREAM) {
            break;
        }
        ASSERT_EQ(status, QWEN3_SPEECH_STATUS_OK);

        if (event.type == QWEN3_SPEECH_EVENT_AUDIO_CHUNK &&
            event.audio_data && event.audio_sample_count > 0) {
            ASSERT_EQ(qwen3_speech_asr_stream_push_audio(
                          asr_stream, event.audio_data, event.audio_sample_count),
                      QWEN3_SPEECH_STATUS_OK);
            total_samples_forwarded += event.audio_sample_count;
        }
        if (event.type == QWEN3_SPEECH_EVENT_FINISHED) {
            tts_finished = true;
        }
    }

    ASSERT_TRUE(tts_finished);
    ASSERT_TRUE(total_samples_forwarded > 0);

    // Signal end of audio and drain ASR.
    ASSERT_EQ(qwen3_speech_asr_stream_flush(asr_stream), QWEN3_SPEECH_STATUS_OK);

    std::string partial_text, final_text;
    ASSERT_TRUE(drain_asr_stream(asr_stream, partial_text, final_text));
    ASSERT_TRUE(final_text.size() > 0);

    qwen3_speech_tts_stream_destroy(tts_stream);
    qwen3_speech_asr_stream_destroy(asr_stream);
    qwen3_speech_asr_model_destroy(asr_model);
    qwen3_speech_tts_model_destroy(tts_model);
    ++g_pass;
}

// TTS -> ASR + aligner roundtrip.
// Synthesize, transcribe, then force-align the transcript against the audio.
TEST(tts_to_asr_then_align) {
    auto tts_path = write_temp_manifest("rt_tts_align.json", k_tts_manifest_json);
    auto asr_path = write_temp_manifest("rt_asr_align.json", k_asr_manifest_json);
    auto align_path = write_temp_manifest("rt_aligner.json", k_aligner_manifest_json);
    auto backend_cfg = cpu_backend_config();

    // TTS.
    qwen3_speech_tts_model_t tts_model = nullptr;
    ASSERT_EQ(qwen3_speech_tts_model_create_with_backend_config(
                  tts_path.c_str(), &backend_cfg, &tts_model),
              QWEN3_SPEECH_STATUS_OK);

    auto tts_params = qwen3_speech_tts_default_params();
    qwen3_speech_audio_buffer_t tts_audio{};
    ASSERT_EQ(qwen3_speech_tts_synthesize(tts_model, "one two three", &tts_params, &tts_audio),
              QWEN3_SPEECH_STATUS_OK);

    // ASR.
    qwen3_speech_asr_model_t asr_model = nullptr;
    ASSERT_EQ(qwen3_speech_asr_model_create_with_backend_config(
                  asr_path.c_str(), &backend_cfg, &asr_model),
              QWEN3_SPEECH_STATUS_OK);

    qwen3_speech_audio_buffer_t asr_input{};
    asr_input.data = tts_audio.data;
    asr_input.sample_count = tts_audio.sample_count;
    asr_input.sample_rate = tts_audio.sample_rate;
    asr_input.channels = tts_audio.channels;

    auto asr_params = qwen3_speech_asr_default_params();
    auto asr_result = qwen3_speech_asr_result_default();
    ASSERT_EQ(qwen3_speech_asr_transcribe(asr_model, &asr_input, &asr_params, &asr_result),
              QWEN3_SPEECH_STATUS_OK);
    ASSERT_TRUE(asr_result.text != nullptr);
    const std::string transcript = asr_result.text;
    ASSERT_TRUE(transcript.size() > 0);
    qwen3_speech_asr_result_free(&asr_result);

    // Aligner: force-align transcript against TTS audio.
    qwen3_speech_aligner_model_t aligner = nullptr;
    ASSERT_EQ(qwen3_speech_aligner_model_create_with_backend_config(
                  align_path.c_str(), &backend_cfg, &aligner),
              QWEN3_SPEECH_STATUS_OK);

    auto align_params = qwen3_speech_aligner_default_params();
    qwen3_speech_alignment_result_t align_result{};
    ASSERT_EQ(qwen3_speech_aligner_align(aligner, &asr_input, transcript.c_str(),
                                          &align_params, &align_result),
              QWEN3_SPEECH_STATUS_OK);
    ASSERT_TRUE(align_result.word_timing_count > 0);
    ASSERT_TRUE(align_result.word_timings != nullptr);

    // Verify timing monotonicity.
    for (uint32_t i = 1; i < align_result.word_timing_count; ++i) {
        ASSERT_GE(align_result.word_timings[i].start_sec,
                  align_result.word_timings[i - 1].start_sec);
    }

    qwen3_speech_alignment_result_free(&align_result);
    qwen3_speech_aligner_model_destroy(aligner);
    qwen3_speech_asr_model_destroy(asr_model);
    qwen3_speech_tts_model_destroy(tts_model);
    ++g_pass;
}

// Speaker-conditioned TTS -> ASR roundtrip.
// Extract a speaker embedding, then synthesize with it and transcribe.
TEST(speaker_conditioned_roundtrip) {
    auto tts_path = write_temp_manifest("rt_tts_speaker.json", k_tts_manifest_json);
    auto asr_path = write_temp_manifest("rt_asr_speaker.json", k_asr_manifest_json);
    auto backend_cfg = cpu_backend_config();

    qwen3_speech_tts_model_t tts_model = nullptr;
    ASSERT_EQ(qwen3_speech_tts_model_create_with_backend_config(
                  tts_path.c_str(), &backend_cfg, &tts_model),
              QWEN3_SPEECH_STATUS_OK);

    // Verify speaker embedding capability.
    auto caps = qwen3_speech_tts_model_capabilities(tts_model);
    ASSERT_TRUE((caps & QWEN3_SPEECH_CAP_SPEAKER_EMBED_EXTRACT) != 0);

    // Generate reference audio (sine wave) and extract embedding.
    static std::vector<float> ref_samples(24000); // 1s at 24kHz
    for (size_t i = 0; i < ref_samples.size(); ++i) {
        double t = static_cast<double>(i) / 24000.0;
        ref_samples[i] = static_cast<float>(0.3 * std::sin(2.0 * 3.14159265358979 * 440.0 * t));
    }
    qwen3_speech_audio_buffer_t ref_audio{};
    ref_audio.data = ref_samples.data();
    ref_audio.sample_count = ref_samples.size();
    ref_audio.sample_rate = 24000;
    ref_audio.channels = 1;

    qwen3_speech_speaker_embed_t embed = nullptr;
    ASSERT_EQ(qwen3_speech_speaker_embed_create(tts_model, &ref_audio, &embed),
              QWEN3_SPEECH_STATUS_OK);
    ASSERT_TRUE(embed != nullptr);

    // Synthesize with speaker conditioning.
    auto tts_params = qwen3_speech_tts_default_params();
    tts_params.speaker = embed;
    qwen3_speech_audio_buffer_t tts_audio{};
    ASSERT_EQ(qwen3_speech_tts_synthesize(tts_model, "speaker voice test", &tts_params, &tts_audio),
              QWEN3_SPEECH_STATUS_OK);
    ASSERT_TRUE(tts_audio.sample_count > 0);

    // Feed to ASR.
    qwen3_speech_asr_model_t asr_model = nullptr;
    ASSERT_EQ(qwen3_speech_asr_model_create_with_backend_config(
                  asr_path.c_str(), &backend_cfg, &asr_model),
              QWEN3_SPEECH_STATUS_OK);

    qwen3_speech_audio_buffer_t asr_input{};
    asr_input.data = tts_audio.data;
    asr_input.sample_count = tts_audio.sample_count;
    asr_input.sample_rate = tts_audio.sample_rate;
    asr_input.channels = tts_audio.channels;

    auto asr_params = qwen3_speech_asr_default_params();
    auto asr_result = qwen3_speech_asr_result_default();
    ASSERT_EQ(qwen3_speech_asr_transcribe(asr_model, &asr_input, &asr_params, &asr_result),
              QWEN3_SPEECH_STATUS_OK);
    ASSERT_TRUE(asr_result.text != nullptr);
    ASSERT_TRUE(std::strlen(asr_result.text) > 0);

    qwen3_speech_asr_result_free(&asr_result);
    qwen3_speech_asr_model_destroy(asr_model);
    qwen3_speech_speaker_embed_destroy(embed);
    qwen3_speech_tts_model_destroy(tts_model);
    ++g_pass;
}

// Multi-language roundtrip: synthesize in Chinese, transcribe; then in English.
TEST(multi_language_roundtrip) {
    auto tts_path = write_temp_manifest("rt_tts_lang.json", k_tts_manifest_json);
    auto asr_path = write_temp_manifest("rt_asr_lang.json", k_asr_manifest_json);
    auto backend_cfg = cpu_backend_config();

    qwen3_speech_tts_model_t tts_model = nullptr;
    ASSERT_EQ(qwen3_speech_tts_model_create_with_backend_config(
                  tts_path.c_str(), &backend_cfg, &tts_model),
              QWEN3_SPEECH_STATUS_OK);

    qwen3_speech_asr_model_t asr_model = nullptr;
    ASSERT_EQ(qwen3_speech_asr_model_create_with_backend_config(
                  asr_path.c_str(), &backend_cfg, &asr_model),
              QWEN3_SPEECH_STATUS_OK);

    struct LangCase {
        const char *lang;
        const char *text;
    };
    LangCase cases[] = {
        {"zh", "\xe4\xbd\xa0\xe5\xa5\xbd\xe4\xb8\x96\xe7\x95\x8c"}, // UTF-8 for Chinese text
        {"en", "hello world"},
    };

    for (const auto &lc : cases) {
        auto tts_params = qwen3_speech_tts_default_params();
        tts_params.language = lc.lang;
        qwen3_speech_audio_buffer_t tts_audio{};
        ASSERT_EQ(qwen3_speech_tts_synthesize(tts_model, lc.text, &tts_params, &tts_audio),
                  QWEN3_SPEECH_STATUS_OK);
        ASSERT_TRUE(tts_audio.sample_count > 0);

        qwen3_speech_audio_buffer_t asr_input{};
        asr_input.data = tts_audio.data;
        asr_input.sample_count = tts_audio.sample_count;
        asr_input.sample_rate = tts_audio.sample_rate;
        asr_input.channels = tts_audio.channels;

        auto asr_params = qwen3_speech_asr_default_params();
        asr_params.language = lc.lang;
        auto asr_result = qwen3_speech_asr_result_default();
        ASSERT_EQ(qwen3_speech_asr_transcribe(asr_model, &asr_input, &asr_params, &asr_result),
                  QWEN3_SPEECH_STATUS_OK);
        ASSERT_TRUE(asr_result.text != nullptr);
        ASSERT_TRUE(std::strlen(asr_result.text) > 0);
        ASSERT_TRUE(asr_result.language != nullptr);

        qwen3_speech_asr_result_free(&asr_result);
    }

    qwen3_speech_asr_model_destroy(asr_model);
    qwen3_speech_tts_model_destroy(tts_model);
    ++g_pass;
}

// Edge case: empty text synthesis should either fail gracefully or produce
// minimal output; the ASR side should handle it.
TEST(empty_text_roundtrip) {
    auto tts_path = write_temp_manifest("rt_tts_empty.json", k_tts_manifest_json);
    auto backend_cfg = cpu_backend_config();

    qwen3_speech_tts_model_t tts_model = nullptr;
    ASSERT_EQ(qwen3_speech_tts_model_create_with_backend_config(
                  tts_path.c_str(), &backend_cfg, &tts_model),
              QWEN3_SPEECH_STATUS_OK);

    auto tts_params = qwen3_speech_tts_default_params();
    qwen3_speech_audio_buffer_t tts_audio{};
    auto status = qwen3_speech_tts_synthesize(tts_model, "", &tts_params, &tts_audio);
    // Either OK with minimal audio or a graceful error — not a crash.
    ASSERT_TRUE(status == QWEN3_SPEECH_STATUS_OK ||
                status == QWEN3_SPEECH_STATUS_INVALID_ARGUMENT);

    qwen3_speech_tts_model_destroy(tts_model);
    ++g_pass;
}

// Shared model reuse: create one TTS model, run multiple roundtrips.
TEST(model_reuse_multiple_roundtrips) {
    auto tts_path = write_temp_manifest("rt_tts_reuse.json", k_tts_manifest_json);
    auto asr_path = write_temp_manifest("rt_asr_reuse.json", k_asr_manifest_json);
    auto backend_cfg = cpu_backend_config();

    qwen3_speech_tts_model_t tts_model = nullptr;
    ASSERT_EQ(qwen3_speech_tts_model_create_with_backend_config(
                  tts_path.c_str(), &backend_cfg, &tts_model),
              QWEN3_SPEECH_STATUS_OK);

    qwen3_speech_asr_model_t asr_model = nullptr;
    ASSERT_EQ(qwen3_speech_asr_model_create_with_backend_config(
                  asr_path.c_str(), &backend_cfg, &asr_model),
              QWEN3_SPEECH_STATUS_OK);

    const char *texts[] = {"first sentence", "second sentence", "third sentence"};
    for (const char *txt : texts) {
        auto tts_params = qwen3_speech_tts_default_params();
        qwen3_speech_audio_buffer_t tts_audio{};
        ASSERT_EQ(qwen3_speech_tts_synthesize(tts_model, txt, &tts_params, &tts_audio),
                  QWEN3_SPEECH_STATUS_OK);
        ASSERT_TRUE(tts_audio.sample_count > 0);

        qwen3_speech_audio_buffer_t asr_input{};
        asr_input.data = tts_audio.data;
        asr_input.sample_count = tts_audio.sample_count;
        asr_input.sample_rate = tts_audio.sample_rate;
        asr_input.channels = tts_audio.channels;

        auto asr_params = qwen3_speech_asr_default_params();
        auto asr_result = qwen3_speech_asr_result_default();
        ASSERT_EQ(qwen3_speech_asr_transcribe(asr_model, &asr_input, &asr_params, &asr_result),
                  QWEN3_SPEECH_STATUS_OK);
        ASSERT_TRUE(asr_result.text != nullptr);
        ASSERT_TRUE(std::strlen(asr_result.text) > 0);
        qwen3_speech_asr_result_free(&asr_result);
    }

    qwen3_speech_asr_model_destroy(asr_model);
    qwen3_speech_tts_model_destroy(tts_model);
    ++g_pass;
}

// ── Main ───────────────────────────────────────────────────────────────────

int main() {
    std::cout << "Running " << get_tests().size() << " TTS->ASR roundtrip integration tests..." << std::endl;
    int total_fail = 0;
    for (auto &t : get_tests()) {
        std::cout << "  " << t.name << " ... " << std::flush;
        int prev_fail = g_fail;
        t.fn();
        if (g_fail > prev_fail) {
            total_fail += (g_fail - prev_fail);
        } else {
            std::cout << "OK" << std::endl;
        }
    }
    std::cout << "\nResults: " << g_pass << " passed, " << total_fail << " failed" << std::endl;
    return total_fail > 0 ? 1 : 0;
}
