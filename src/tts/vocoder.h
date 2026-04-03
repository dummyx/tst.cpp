#ifndef QWEN3_SPEECH_TTS_VOCODER_H
#define QWEN3_SPEECH_TTS_VOCODER_H

#include "qwen3_speech/status.h"
#include "qwen3_speech/audio_buffer.h"
#include "qwen3_speech/model_manifest.h"
#include "qwen3_speech/backend.h"

#include <cstdint>
#include <vector>

namespace qwen3_speech {

/// Vocoder converts discrete speech codes into waveform audio.
class Vocoder {
public:
    Vocoder() = default;
    ~Vocoder() = default;

    // Non-copyable, movable.
    Vocoder(const Vocoder &) = delete;
    Vocoder &operator=(const Vocoder &) = delete;
    Vocoder(Vocoder &&) = default;
    Vocoder &operator=(Vocoder &&) = default;

    /// Load vocoder weights from the manifest / backend.
    Status load(const ModelManifest &manifest, BackendContext *backend);

    /// Decode speech codes into a waveform AudioBuffer.
    Result<AudioBuffer> decode(const int32_t *codes, size_t count);

    /// Convenience overload accepting a vector.
    Result<AudioBuffer> decode(const std::vector<int32_t> &codes);

    bool is_loaded() const { return loaded_; }
    int32_t sample_rate() const { return sample_rate_; }

private:
    bool loaded_ = false;
    int32_t sample_rate_ = 24000; // Qwen3-TTS default
    int32_t codes_per_frame_ = 8;
    int32_t frame_samples_ = 480;
    BackendContext *backend_ = nullptr;
};

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_TTS_VOCODER_H
