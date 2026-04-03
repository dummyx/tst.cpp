#ifndef QWEN3_SPEECH_ASR_MEL_SPECTROGRAM_H
#define QWEN3_SPEECH_ASR_MEL_SPECTROGRAM_H

#include "qwen3_speech/audio_buffer.h"
#include "qwen3_speech/status.h"

#include <cstdint>
#include <vector>

namespace qwen3_speech {

// Configuration for mel spectrogram computation.
struct MelSpectrogramConfig {
    int32_t n_fft       = 400;
    int32_t hop_length  = 160;
    int32_t n_mels      = 80;
    int32_t sample_rate = 16000;
};

// Computes log-mel spectrogram features from raw audio.
//
// Uses an in-place radix-2 Cooley-Tukey FFT with Hann windowing
// and triangular mel filter bank.
//
// Thread-safety: thread-compatible (one thread at a time per instance).
class MelSpectrogram {
public:
    explicit MelSpectrogram(const MelSpectrogramConfig &config);
    ~MelSpectrogram();

    // Non-copyable, movable.
    MelSpectrogram(const MelSpectrogram &) = delete;
    MelSpectrogram &operator=(const MelSpectrogram &) = delete;
    MelSpectrogram(MelSpectrogram &&) noexcept;
    MelSpectrogram &operator=(MelSpectrogram &&) noexcept;

    // Compute log-mel spectrogram from an audio buffer.
    //
    // Input must be mono float32 PCM at the configured sample rate.
    //
    // The returned vector is laid out as [n_mels x n_frames] in row-major order.
    Result<std::vector<float>> compute(const AudioBuffer &audio) const;

    // Returns the number of frames that would be produced for a given sample count.
    int32_t expected_frames(size_t sample_count) const;

    // Access configuration.
    const MelSpectrogramConfig &config() const { return config_; }

private:
    // Precompute mel filter bank weights.
    void build_mel_filters();

    MelSpectrogramConfig config_;
    // Mel filter bank: [n_mels x (n_fft/2 + 1)] row-major.
    std::vector<float> mel_filters_;
};

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_ASR_MEL_SPECTROGRAM_H
