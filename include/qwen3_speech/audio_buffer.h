#ifndef QWEN3_SPEECH_AUDIO_BUFFER_H
#define QWEN3_SPEECH_AUDIO_BUFFER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qwen3_speech_audio_buffer {
    float *data;
    size_t sample_count;
    int32_t sample_rate;
    int32_t channels;
} qwen3_speech_audio_buffer_t;

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#include <vector>
#include <cstdint>

namespace qwen3_speech {

class AudioBuffer {
public:
    AudioBuffer() : sample_rate_(0), channels_(0) {}
    AudioBuffer(int32_t sample_rate, int32_t channels)
        : sample_rate_(sample_rate), channels_(channels) {}
    AudioBuffer(std::vector<float> data, int32_t sample_rate, int32_t channels = 1)
        : data_(std::move(data)), sample_rate_(sample_rate), channels_(channels) {}

    float *data() { return data_.data(); }
    const float *data() const { return data_.data(); }
    size_t sample_count() const { return data_.size(); }
    int32_t sample_rate() const { return sample_rate_; }
    int32_t channels() const { return channels_; }
    bool empty() const { return data_.empty(); }

    void resize(size_t count) { data_.resize(count); }
    void append(const float *samples, size_t count) {
        data_.insert(data_.end(), samples, samples + count);
    }
    void clear() { data_.clear(); }

    qwen3_speech_audio_buffer_t as_c() {
        return { data_.data(),
                 data_.size(),
                 sample_rate_,
                 channels_ };
    }

    std::vector<float> &samples() { return data_; }
    const std::vector<float> &samples() const { return data_; }

private:
    std::vector<float> data_;
    int32_t sample_rate_;
    int32_t channels_;
};

} // namespace qwen3_speech
#endif

#endif /* QWEN3_SPEECH_AUDIO_BUFFER_H */
