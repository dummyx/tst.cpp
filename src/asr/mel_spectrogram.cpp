#include "mel_spectrogram.h"
#include "../common/logging.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace qwen3_speech {

// ---------------------------------------------------------------------------
// Mel filter bank helpers
// ---------------------------------------------------------------------------

static float hz_to_mel(float hz) {
    return 2595.0f * std::log10(1.0f + hz / 700.0f);
}

static float mel_to_hz(float mel) {
    return 700.0f * (std::pow(10.0f, mel / 2595.0f) - 1.0f);
}

// ---------------------------------------------------------------------------
// In-place iterative Cooley-Tukey FFT (radix-2, decimation-in-time)
// ---------------------------------------------------------------------------

static void fft_radix2(std::vector<float> &real, std::vector<float> &imag) {
    const int32_t N = static_cast<int32_t>(real.size());
    if (N <= 1) return;

    // Bit-reversal permutation.
    int32_t j = 0;
    for (int32_t i = 1; i < N; ++i) {
        int32_t bit = N >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            std::swap(real[i], real[j]);
            std::swap(imag[i], imag[j]);
        }
    }

    // Butterfly operations.
    for (int32_t len = 2; len <= N; len <<= 1) {
        float ang = -2.0f * static_cast<float>(M_PI) / static_cast<float>(len);
        float w_re = std::cos(ang);
        float w_im = std::sin(ang);

        for (int32_t i = 0; i < N; i += len) {
            float cur_re = 1.0f, cur_im = 0.0f;
            for (int32_t k = 0; k < len / 2; ++k) {
                float u_re = real[i + k];
                float u_im = imag[i + k];
                float v_re = cur_re * real[i + k + len / 2] - cur_im * imag[i + k + len / 2];
                float v_im = cur_re * imag[i + k + len / 2] + cur_im * real[i + k + len / 2];

                real[i + k]           = u_re + v_re;
                imag[i + k]           = u_im + v_im;
                real[i + k + len / 2] = u_re - v_re;
                imag[i + k + len / 2] = u_im - v_im;

                float new_re = cur_re * w_re - cur_im * w_im;
                float new_im = cur_re * w_im + cur_im * w_re;
                cur_re = new_re;
                cur_im = new_im;
            }
        }
    }
}

static bool is_power_of_two(int32_t n) {
    return n > 0 && (n & (n - 1)) == 0;
}

static int32_t next_power_of_two(int32_t n) {
    if (n <= 1) return 1;
    int32_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

// ---------------------------------------------------------------------------
// MelSpectrogram lifecycle
// ---------------------------------------------------------------------------

MelSpectrogram::MelSpectrogram(const MelSpectrogramConfig &config)
    : config_(config) {
    build_mel_filters();
}

MelSpectrogram::~MelSpectrogram() = default;

MelSpectrogram::MelSpectrogram(MelSpectrogram &&other) noexcept
    : config_(other.config_),
      mel_filters_(std::move(other.mel_filters_)) {}

MelSpectrogram &MelSpectrogram::operator=(MelSpectrogram &&other) noexcept {
    if (this != &other) {
        config_ = other.config_;
        mel_filters_ = std::move(other.mel_filters_);
    }
    return *this;
}

// ---------------------------------------------------------------------------
// Build mel filter bank
// ---------------------------------------------------------------------------

void MelSpectrogram::build_mel_filters() {
    const int32_t n_fft_bins = config_.n_fft / 2 + 1;
    const int32_t n_mels     = config_.n_mels;
    const float   sr         = static_cast<float>(config_.sample_rate);

    mel_filters_.resize(static_cast<size_t>(n_mels) * n_fft_bins, 0.0f);

    const float mel_low  = hz_to_mel(0.0f);
    const float mel_high = hz_to_mel(sr / 2.0f);

    // n_mels + 2 boundary points equally spaced on the mel scale.
    std::vector<float> mel_points(static_cast<size_t>(n_mels) + 2);
    for (int32_t i = 0; i < n_mels + 2; ++i) {
        float mel = mel_low + (mel_high - mel_low) * i / (n_mels + 1);
        mel_points[i] = mel_to_hz(mel);
    }

    // Convert Hz centre frequencies to FFT bin indices (fractional).
    std::vector<float> bin_freqs(static_cast<size_t>(n_mels) + 2);
    for (int32_t i = 0; i < n_mels + 2; ++i) {
        bin_freqs[i] = mel_points[i] * config_.n_fft / sr;
    }

    // Build triangular filters.
    for (int32_t m = 0; m < n_mels; ++m) {
        const float left   = bin_freqs[m];
        const float center = bin_freqs[m + 1];
        const float right  = bin_freqs[m + 2];

        for (int32_t k = 0; k < n_fft_bins; ++k) {
            float fk = static_cast<float>(k);
            float weight = 0.0f;

            if (fk > left && fk < center && center > left) {
                weight = (fk - left) / (center - left);
            } else if (fk >= center && fk < right && right > center) {
                weight = (right - fk) / (right - center);
            }

            mel_filters_[static_cast<size_t>(m) * n_fft_bins + k] = weight;
        }
    }

    QWEN3_LOG_INFO("mel filter bank: n_mels=%d, n_fft=%d, hop=%d, sr=%d",
                   n_mels, config_.n_fft, config_.hop_length, config_.sample_rate);
}

// ---------------------------------------------------------------------------
// Compute log-mel spectrogram
// ---------------------------------------------------------------------------

Result<std::vector<float>> MelSpectrogram::compute(const AudioBuffer &audio) const {
    if (audio.empty()) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "mel_spectrogram: input audio buffer is empty");
    }

    if (audio.channels() != 1) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "mel_spectrogram: expected mono audio (channels=1)");
    }

    if (audio.sample_rate() != config_.sample_rate) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "mel_spectrogram: sample rate mismatch (expected "
                      + std::to_string(config_.sample_rate) + ", got "
                      + std::to_string(audio.sample_rate()) + ")");
    }

    if (config_.n_fft < 2) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "mel_spectrogram: n_fft must be >= 2");
    }

    const float *samples   = audio.data();
    const size_t n_samples = audio.sample_count();
    const int32_t n_fft    = config_.n_fft;
    const int32_t hop      = config_.hop_length;
    const int32_t n_mels   = config_.n_mels;
    const int32_t n_fft_bins = n_fft / 2 + 1;
    // Pad to the next power of two for an efficient radix-2 FFT.
    const int32_t fft_size = is_power_of_two(n_fft) ? n_fft : next_power_of_two(n_fft);

    // Compute number of frames.
    int32_t n_frames;
    if (n_samples < static_cast<size_t>(n_fft)) {
        n_frames = 1;
    } else {
        n_frames = static_cast<int32_t>((n_samples - n_fft) / hop) + 1;
    }

    // Pre-compute Hann window.
    std::vector<float> window(n_fft);
    for (int32_t i = 0; i < n_fft; ++i) {
        window[i] = 0.5f * (1.0f - std::cos(2.0f * static_cast<float>(M_PI) * i / (n_fft - 1)));
    }

    // Allocate output: [n_mels × n_frames] row-major.
    std::vector<float> mel_out(static_cast<size_t>(n_mels) * n_frames, 0.0f);

    // Scratch buffers sized for the (possibly padded) FFT.
    std::vector<float> fft_re(fft_size, 0.0f);
    std::vector<float> fft_im(fft_size, 0.0f);
    std::vector<float> power_spectrum(n_fft_bins, 0.0f);

    for (int32_t f = 0; f < n_frames; ++f) {
        int32_t start = f * hop;

        // Apply Hann window to the frame, zero-pad to fft_size.
        for (int32_t i = 0; i < n_fft; ++i) {
            int32_t idx = start + i;
            float sample = (idx >= 0 && idx < static_cast<int32_t>(n_samples)) ? samples[idx] : 0.0f;
            fft_re[i] = sample * window[i];
        }
        for (int32_t i = n_fft; i < fft_size; ++i) {
            fft_re[i] = 0.0f;
        }
        std::fill(fft_im.begin(), fft_im.end(), 0.0f);

        fft_radix2(fft_re, fft_im);
        for (int32_t k = 0; k < n_fft_bins; ++k) {
            power_spectrum[k] = fft_re[k] * fft_re[k] + fft_im[k] * fft_im[k];
        }

        // Apply mel filter bank and log.
        for (int32_t m = 0; m < n_mels; ++m) {
            float sum = 0.0f;
            for (int32_t k = 0; k < n_fft_bins; ++k) {
                sum += mel_filters_[static_cast<size_t>(m) * n_fft_bins + k] * power_spectrum[k];
            }
            // Log mel: log(max(sum, eps)).
            mel_out[static_cast<size_t>(m) * n_frames + f] =
                std::log(std::max(sum, 1e-10f));
        }
    }

    return mel_out;
}

// ---------------------------------------------------------------------------
// Expected frames
// ---------------------------------------------------------------------------

int32_t MelSpectrogram::expected_frames(size_t sample_count) const {
    if (sample_count == 0 || config_.hop_length <= 0) {
        return 0;
    }
    if (sample_count < static_cast<size_t>(config_.n_fft)) {
        return 1;
    }
    return static_cast<int32_t>((sample_count - config_.n_fft) / config_.hop_length) + 1;
}

} // namespace qwen3_speech
