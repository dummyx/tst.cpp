#ifndef QWEN3_SPEECH_COMMON_RESAMPLER_H
#define QWEN3_SPEECH_COMMON_RESAMPLER_H

#include "qwen3_speech/audio_buffer.h"
#include "qwen3_speech/status.h"

#include <cstdint>

namespace qwen3_speech {

// Simple linear-interpolation resampler for sample rate conversion.
// Operates on mono float32 PCM data.
class Resampler {
public:
    // Resample an AudioBuffer from its current sample rate to target_rate.
    // If the buffer is multi-channel, it is first mixed down to mono.
    static Result<AudioBuffer> resample(const AudioBuffer &input, int32_t target_rate);

    // Resample raw float samples.
    static Result<AudioBuffer> resample(const float *data, size_t sample_count,
                                        int32_t source_rate, int32_t target_rate,
                                        int32_t channels = 1);

    // Mix multi-channel audio to mono (simple average).
    static AudioBuffer mix_to_mono(const AudioBuffer &input);
};

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_COMMON_RESAMPLER_H
