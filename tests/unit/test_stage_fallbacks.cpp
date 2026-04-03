// Unit tests for deterministic stage-level fallback implementations.

#include "qwen3_speech/audio_buffer.h"
#include "qwen3_speech/backend.h"
#include "qwen3_speech/model_manifest.h"

#include "asr/audio_injection.h"
#include "asr/ref_impl/stream_text_assembly.h"
#include "asr/ref_impl/text_normalization.h"
#include "asr/text_decoder.h"
#include "tts/audio_tokenizer.h"
#include "tts/transformer.h"

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using namespace qwen3_speech;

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

#define ASSERT_OK(expr) do { \
    auto _status = (expr); \
    if (!_status.is_ok()) { \
        std::cerr << "FAIL: expected OK but got: " << _status.message() \
                  << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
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

namespace {

class TestBackendContext final : public BackendContext {
public:
    qwen3_speech_backend_type_t type() const override {
        return QWEN3_SPEECH_BACKEND_CPU;
    }

    const char *name() const override {
        return "test-backend";
    }

    qwen3_speech_backend_caps_t capabilities() const override {
        return QWEN3_SPEECH_BCAP_CPU | QWEN3_SPEECH_BCAP_STREAMING_SUPPORTED;
    }
};

AudioBuffer make_sine_audio(int32_t sample_rate, double duration_sec) {
    const size_t sample_count = static_cast<size_t>(sample_rate * duration_sec);
    std::vector<float> samples(sample_count);
    for (size_t i = 0; i < sample_count; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(sample_rate);
        samples[i] = static_cast<float>(0.3 * std::sin(2.0 * 3.14159265358979323846 * 220.0 * t));
    }
    return AudioBuffer(std::move(samples), sample_rate, 1);
}

ModelManifest make_audio_tokenizer_manifest() {
    ModelManifest manifest;
    manifest.model_id = "test-audio-tokenizer";
    manifest.model_type = QWEN3_SPEECH_MODEL_AUDIO_TOKENIZER;
    manifest.sample_rate = 24000;
    manifest.capabilities = QWEN3_SPEECH_CAP_AUDIO_TOKENIZER_ENCODE |
                            QWEN3_SPEECH_CAP_AUDIO_TOKENIZER_DECODE;
    manifest.metadata["codebook_size"] = "256";
    manifest.metadata["n_codebooks"] = "8";
    manifest.metadata["frame_rate"] = "50";
    return manifest;
}

ModelManifest make_asr_manifest() {
    ModelManifest manifest;
    manifest.model_id = "test-asr-stage";
    manifest.model_type = QWEN3_SPEECH_MODEL_ASR;
    manifest.sample_rate = 16000;
    manifest.metadata["encoder_dim"] = "4";
    manifest.metadata["decoder_dim"] = "6";
    manifest.metadata["n_audio_tokens"] = "2";
    manifest.metadata["vocab_size"] = "128";
    return manifest;
}

ModelManifest make_tts_manifest() {
    ModelManifest manifest;
    manifest.model_id = "test-tts-stage";
    manifest.model_type = QWEN3_SPEECH_MODEL_TTS;
    manifest.sample_rate = 24000;
    manifest.metadata["codec_vocab_size"] = "128";
    manifest.metadata["codes_per_frame"] = "4";
    manifest.metadata["default_frame_count"] = "32";
    return manifest;
}

} // namespace

TEST(audio_tokenizer_roundtrip) {
    TestBackendContext backend;
    AudioTokenizerImpl tokenizer;
    auto manifest = make_audio_tokenizer_manifest();

    ASSERT_OK(tokenizer.load(manifest, &backend));
    ASSERT_TRUE(tokenizer.is_loaded());

    auto audio = make_sine_audio(24000, 0.36);
    auto codes_result = tokenizer.encode(audio);
    ASSERT_TRUE(codes_result.is_ok());
    ASSERT_TRUE(!codes_result.value().empty());
    ASSERT_EQ(codes_result.value().size() % 8U, 0U);

    auto decode_result = tokenizer.decode(codes_result.value().data(), codes_result.value().size());
    ASSERT_TRUE(decode_result.is_ok());
    ASSERT_EQ(decode_result.value().sample_rate(), 24000);
    ASSERT_EQ(decode_result.value().channels(), 1);
    ASSERT_TRUE(decode_result.value().sample_count() > 0);
    ++g_pass;
}

TEST(audio_tokenizer_rejects_noncanonical_audio) {
    TestBackendContext backend;
    AudioTokenizerImpl tokenizer;
    auto manifest = make_audio_tokenizer_manifest();
    ASSERT_OK(tokenizer.load(manifest, &backend));

    AudioBuffer wrong_rate(std::vector<float>(400, 0.1f), 16000, 1);
    auto wrong_rate_result = tokenizer.encode(wrong_rate);
    ASSERT_TRUE(!wrong_rate_result.is_ok());
    ASSERT_EQ(wrong_rate_result.status().code(), QWEN3_SPEECH_STATUS_INVALID_ARGUMENT);

    AudioBuffer stereo(std::vector<float>(400, 0.1f), 24000, 2);
    auto stereo_result = tokenizer.encode(stereo);
    ASSERT_TRUE(!stereo_result.is_ok());
    ASSERT_EQ(stereo_result.status().code(), QWEN3_SPEECH_STATUS_INVALID_ARGUMENT);
    ++g_pass;
}

TEST(audio_injection_projects_audio_and_tokens) {
    TestBackendContext backend;
    AudioInjection injection;
    auto manifest = make_asr_manifest();

    ASSERT_OK(injection.load(manifest, &backend));
    ASSERT_TRUE(injection.is_loaded());

    const std::vector<float> encoder_output = {
        0.1f, 0.2f, 0.3f, 0.4f,
        0.5f, 0.4f, 0.3f, 0.2f,
        -0.2f, -0.1f, 0.0f, 0.1f,
    };
    const std::vector<int32_t> text_tokens = {17, 29};

    auto combined_result = injection.prepare(encoder_output, text_tokens);
    ASSERT_TRUE(combined_result.is_ok());
    ASSERT_EQ(combined_result.value().size(), 24U);
    ASSERT_TRUE(std::fabs(combined_result.value()[0]) > 0.0f);
    ASSERT_TRUE(std::fabs(combined_result.value()[18]) > 0.0f);
    ++g_pass;
}

TEST(text_decoder_accepts_injected_decoder_space) {
    TestBackendContext backend;
    auto manifest = make_asr_manifest();

    AudioInjection injection;
    ASSERT_OK(injection.load(manifest, &backend));

    TextDecoder decoder;
    ASSERT_OK(decoder.load(manifest, &backend));

    const std::vector<float> encoder_output = {
        0.25f, 0.10f, 0.05f, 0.02f,
        0.22f, 0.11f, 0.06f, 0.01f,
        0.28f, 0.14f, 0.04f, 0.03f,
    };
    const std::vector<int32_t> prompt_tokens = {1, 1000 + 'e', 1000 + 'n'};
    auto injected_result = injection.prepare(encoder_output, prompt_tokens);
    ASSERT_TRUE(injected_result.is_ok());

    DecoderParams params;
    params.language = "en";
    auto decode_result = decoder.decode(injected_result.value(), params);
    ASSERT_TRUE(decode_result.is_ok());
    ASSERT_TRUE(!decode_result.value().text.empty());
    ASSERT_EQ(decode_result.value().language, std::string("en"));
    ASSERT_TRUE(!decode_result.value().word_timings.empty());
    ++g_pass;
}

TEST(text_decoder_stream_matches_batch_decode) {
    TestBackendContext backend;
    auto manifest = make_asr_manifest();

    AudioInjection injection;
    ASSERT_OK(injection.load(manifest, &backend));

    TextDecoder decoder;
    ASSERT_OK(decoder.load(manifest, &backend));

    const std::vector<float> encoder_chunk_a = {
        0.25f, 0.10f, 0.05f, 0.02f,
        0.22f, 0.11f, 0.06f, 0.01f,
    };
    const std::vector<float> encoder_chunk_b = {
        0.28f, 0.14f, 0.04f, 0.03f,
        0.31f, 0.15f, 0.08f, 0.02f,
        0.18f, 0.09f, 0.05f, 0.01f,
    };
    const std::vector<int32_t> prompt_tokens = {1, 1000 + 'e', 1000 + 'n'};

    auto combined_a = injection.prepare(encoder_chunk_a, prompt_tokens);
    ASSERT_TRUE(combined_a.is_ok());
    auto combined_b = injection.prepare(encoder_chunk_b, {});
    ASSERT_TRUE(combined_b.is_ok());

    std::vector<float> batch_input = combined_a.value();
    batch_input.insert(batch_input.end(), combined_b.value().begin(), combined_b.value().end());

    DecoderParams params;
    params.language = "en";
    auto batch_result = decoder.decode(batch_input, params);
    ASSERT_TRUE(batch_result.is_ok());

    TextDecoderStreamState stream_state;
    ASSERT_OK(decoder.start_stream(params, &stream_state));
    ASSERT_OK(decoder.append_stream_input(stream_state, combined_a.value()));
    auto partial_result = decoder.current_stream_result(stream_state);
    ASSERT_TRUE(partial_result.is_ok());
    ASSERT_EQ(partial_result.value().language, std::string("en"));

    ASSERT_OK(decoder.append_stream_input(stream_state, combined_b.value()));
    ASSERT_OK(decoder.finalize_stream(stream_state));
    auto final_result = decoder.current_stream_result(stream_state);
    ASSERT_TRUE(final_result.is_ok());

    ASSERT_EQ(final_result.value().text, batch_result.value().text);
    ASSERT_EQ(final_result.value().word_timings.size(), batch_result.value().word_timings.size());
    ++g_pass;
}

TEST(reference_asr_text_normalization) {
    const std::string raw = "language EnglishThis is a test transcript.";
    ASSERT_EQ(detect_reference_language(raw), std::string("english"));
    ASSERT_EQ(strip_reference_language_prefix(raw),
              std::string("This is a test transcript."));

    const std::string untouched = "plain transcript";
    ASSERT_TRUE(detect_reference_language(untouched).empty());
    ASSERT_EQ(strip_reference_language_prefix(untouched), untouched);
    ++g_pass;
}

TEST(reference_asr_stream_text_assembly) {
    ASSERT_EQ(common_prefix_text("this is a partial", "this is a final"),
              std::string("this is a"));
    ASSERT_EQ(common_prefix_text("later words only", "different start"),
              std::string());

    ASSERT_EQ(merge_text_with_overlap("this is a", "a longer transcript"),
              std::string("this is a longer transcript"));
    ASSERT_EQ(merge_text_with_overlap("hello world", "this is new"),
              std::string("hello world this is new"));
    ++g_pass;
}

TEST(transformer_stream_matches_batch_generation) {
    TestBackendContext backend;
    auto manifest = make_tts_manifest();

    TTSTransformer transformer;
    ASSERT_OK(transformer.load(manifest, &backend));

    const std::vector<int32_t> prompt_tokens = {11, 22, 33, 44, 55};
    TransformerGenerateParams params;
    params.max_new_tokens = 48;
    params.seed = 1234;

    auto batch_result = transformer.generate(prompt_tokens, nullptr, params);
    ASSERT_TRUE(batch_result.is_ok());
    ASSERT_TRUE(!batch_result.value().empty());

    TransformerStreamState state;
    ASSERT_OK(transformer.start_stream(prompt_tokens, nullptr, params, &state));

    std::vector<int32_t> streamed_codes;
    while (state.produced_codes < state.total_codes) {
        auto chunk_result = transformer.generate_next_chunk(state, 7);
        ASSERT_TRUE(chunk_result.is_ok());
        streamed_codes.insert(streamed_codes.end(),
                              chunk_result.value().begin(),
                              chunk_result.value().end());
    }

    ASSERT_EQ(streamed_codes.size(), batch_result.value().size());
    for (size_t i = 0; i < streamed_codes.size(); ++i) {
        ASSERT_EQ(streamed_codes[i], batch_result.value()[i]);
    }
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
