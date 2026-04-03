// Unit tests for the mel spectrogram module.

#include "qwen3_speech/audio_buffer.h"
#include "qwen3_speech/status.h"
#include "asr/mel_spectrogram.h"

#include <cmath>
#include <iostream>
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

// --- Tests ---

TEST(mel_config_defaults) {
    MelSpectrogramConfig config;
    ASSERT_EQ(config.n_fft, 400);
    ASSERT_EQ(config.hop_length, 160);
    ASSERT_EQ(config.n_mels, 80);
    ASSERT_EQ(config.sample_rate, 16000);
    ++g_pass;
}

TEST(mel_expected_frames) {
    MelSpectrogramConfig config;
    MelSpectrogram mel(config);
    int32_t frames = mel.expected_frames(16000);
    ASSERT_EQ(frames, 100);
    ++g_pass;
}

TEST(mel_expected_frames_zero) {
    MelSpectrogramConfig config;
    MelSpectrogram mel(config);
    ASSERT_EQ(mel.expected_frames(0), 0);
    ++g_pass;
}

TEST(mel_compute_empty) {
    MelSpectrogramConfig config;
    MelSpectrogram mel(config);
    AudioBuffer empty_buf(16000, 1);
    auto result = mel.compute(empty_buf);
    ASSERT_TRUE(!result.is_ok());
    ++g_pass;
}

TEST(mel_compute_wrong_sample_rate) {
    MelSpectrogramConfig config;
    MelSpectrogram mel(config);
    std::vector<float> samples(1600, 0.5f);
    AudioBuffer buf(std::vector<float>(samples), 44100, 1);
    auto result = mel.compute(buf);
    ASSERT_TRUE(!result.is_ok());
    ++g_pass;
}

TEST(mel_compute_wrong_channels) {
    MelSpectrogramConfig config;
    MelSpectrogram mel(config);
    std::vector<float> samples(3200, 0.5f);
    AudioBuffer buf(std::vector<float>(samples), 16000, 2);
    auto result = mel.compute(buf);
    ASSERT_TRUE(!result.is_ok());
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
