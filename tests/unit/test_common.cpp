// Unit tests for common utilities: AudioBuffer, WAV I/O, Resampler.

#include "qwen3_speech/audio_buffer.h"
#include "qwen3_speech/status.h"

#include "common/audio_format.h"
#include "common/resampler.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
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

#define ASSERT_OK(s) do { \
    if (!(s).is_ok()) { \
        std::cerr << "FAIL: expected OK but got: " << (s).message() << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        ++g_fail; \
        return; \
    } \
} while(0)

#define ASSERT_ABS_EQ(a, b, eps) do { \
    if (std::fabs((a) - (b)) > (eps)) { \
        std::cerr << "FAIL: |" << #a << " - " << #b << "| > " << (eps) \
                  << " (" << (a) << " vs " << (b) << ") at " << __FILE__ << ":" << __LINE__ << std::endl; \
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

// --- AudioBuffer ---

TEST(test_audio_buffer_default) {
    AudioBuffer buf;
    ASSERT_EQ(buf.sample_count(), 0u);
    ASSERT_EQ(buf.sample_rate(), 0);
    ASSERT_EQ(buf.channels(), 0);
    ASSERT_TRUE(buf.empty());
    ++g_pass;
}

TEST(test_audio_buffer_construct) {
    std::vector<float> samples = {0.1f, 0.2f, 0.3f, 0.4f};
    AudioBuffer buf(samples, 44100, 2);
    ASSERT_EQ(buf.sample_count(), 4u);
    ASSERT_EQ(buf.sample_rate(), 44100);
    ASSERT_EQ(buf.channels(), 2);
    ASSERT_TRUE(!buf.empty());
    ++g_pass;
}

TEST(test_audio_buffer_append) {
    AudioBuffer buf(16000, 1);
    float more[] = {0.5f, 0.6f};
    buf.append(more, 2);
    ASSERT_EQ(buf.sample_count(), 2u);
    ASSERT_ABS_EQ(buf.data()[0], 0.5f, 1e-6f);
    ASSERT_ABS_EQ(buf.data()[1], 0.6f, 1e-6f);
    ++g_pass;
}

// --- WAV I/O ---

TEST(test_wav_roundtrip_float) {
    const char *path = "/tmp/qwen3_test_float.wav";
    std::vector<float> samples(4410);
    for (size_t i = 0; i < samples.size(); ++i) {
        samples[i] = 0.5f * std::sin(2.0f * 3.14159265f * 440.0f * i / 44100.0f);
    }

    AudioBuffer original(std::vector<float>(samples), 44100, 1);
    auto write_status = wav_write(path, original);
    ASSERT_OK(write_status);

    auto read_result = wav_read(path);
    ASSERT_OK(read_result.status());

    auto &loaded = read_result.value();
    ASSERT_EQ(loaded.sample_rate(), 44100);
    ASSERT_EQ(loaded.channels(), 1);
    ASSERT_EQ(loaded.sample_count(), samples.size());

    for (size_t i = 0; i < samples.size(); ++i) {
        ASSERT_ABS_EQ(loaded.data()[i], samples[i], 1e-6f);
    }

    std::remove(path);
    ++g_pass;
}

TEST(test_wav_roundtrip_int16) {
    const char *path = "/tmp/qwen3_test_int16.wav";
    std::vector<float> samples = {0.0f, 0.25f, 0.5f, 0.75f, 1.0f, -1.0f};
    AudioBuffer original(std::vector<float>(samples), 22050, 1);

    auto write_status = wav_write_int16(path, original);
    ASSERT_OK(write_status);

    auto read_result = wav_read(path);
    ASSERT_OK(read_result.status());

    auto &loaded = read_result.value();
    ASSERT_EQ(loaded.sample_count(), samples.size());

    for (size_t i = 0; i < samples.size(); ++i) {
        ASSERT_ABS_EQ(loaded.data()[i], samples[i], 5e-5f);
    }

    std::remove(path);
    ++g_pass;
}

TEST(test_wav_memory_roundtrip) {
    std::vector<float> samples = {0.1f, 0.2f, 0.3f};
    AudioBuffer original(std::vector<float>(samples), 16000, 1);

    auto mem_result = wav_write_memory(original);
    ASSERT_OK(mem_result.status());

    auto read_result = wav_read_memory(mem_result.value().data(), mem_result.value().size());
    ASSERT_OK(read_result.status());

    auto &loaded = read_result.value();
    ASSERT_EQ(loaded.sample_count(), 3u);
    for (size_t i = 0; i < samples.size(); ++i) {
        ASSERT_ABS_EQ(loaded.data()[i], samples[i], 1e-6f);
    }
    ++g_pass;
}

TEST(test_wav_invalid_input) {
    auto r = wav_read("/tmp/nonexistent_file_12345.wav");
    ASSERT_TRUE(!r.is_ok());
    ++g_pass;
}

// --- Resampler ---

TEST(test_resample_identity) {
    std::vector<float> samples = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f};
    AudioBuffer original(std::vector<float>(samples), 16000, 1);

    auto result = Resampler::resample(original, 16000);
    ASSERT_OK(result.status());
    auto &resampled = result.value();
    ASSERT_EQ(resampled.sample_rate(), 16000);
    ASSERT_EQ(resampled.sample_count(), 5u);
    for (size_t i = 0; i < samples.size(); ++i) {
        ASSERT_ABS_EQ(resampled.data()[i], samples[i], 1e-6f);
    }
    ++g_pass;
}

TEST(test_resample_upsample) {
    std::vector<float> samples = {0.0f, 1.0f, 0.0f};
    AudioBuffer original(std::vector<float>(samples), 16000, 1);
    auto result = Resampler::resample(original, 32000);
    ASSERT_OK(result.status());
    auto &resampled = result.value();
    ASSERT_EQ(resampled.sample_rate(), 32000);
    ASSERT_EQ(resampled.channels(), 1);
    ASSERT_TRUE(resampled.sample_count() >= 5u && resampled.sample_count() <= 7u);
    ++g_pass;
}

TEST(test_resample_mono_mix) {
    std::vector<float> stereo = {0.2f, 0.8f, 0.4f, 0.6f};
    AudioBuffer buf(std::vector<float>(stereo), 16000, 2);
    auto mono = Resampler::mix_to_mono(buf);
    ASSERT_EQ(mono.channels(), 1);
    ASSERT_EQ(mono.sample_rate(), 16000);
    ASSERT_EQ(mono.sample_count(), 2u);
    ASSERT_ABS_EQ(mono.data()[0], 0.5f, 1e-6f);
    ASSERT_ABS_EQ(mono.data()[1], 0.5f, 1e-6f);
    ++g_pass;
}

TEST(test_resample_stereo_to_mono_via_resample) {
    std::vector<float> stereo = {0.2f, 0.8f, 0.4f, 0.6f};
    AudioBuffer buf(std::vector<float>(stereo), 16000, 2);
    auto result = Resampler::resample(buf, 16000);
    ASSERT_OK(result.status());
    auto &mono = result.value();
    ASSERT_EQ(mono.channels(), 1);
    ASSERT_EQ(mono.sample_count(), 2u);
    ++g_pass;
}

int main() {
    std::cout << "Running " << tests().size() << " tests..." << std::endl;
    for (auto &t : tests()) {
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
