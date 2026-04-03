#ifndef QWEN3_SPEECH_COMMON_PROGRESS_H
#define QWEN3_SPEECH_COMMON_PROGRESS_H

#include <cstdint>
#include <functional>
#include <string>

namespace qwen3_speech {

/// Identifies the current pipeline stage for progress reporting.
enum class ProgressStage : int32_t {
    LOAD            = 0,
    TOKENIZE        = 1,
    FEATURE_EXTRACT = 2,
    ENCODE          = 3,
    DECODE          = 4,
    GENERATE        = 5,
    ALIGNMENT       = 6,
    AUDIO_DECODE    = 7,
    END_TO_END      = 8,
};

/// Progress callback signature.
///   stage    – which pipeline stage is running
///   progress – 0.0 to 1.0 (estimated)
///   message  – optional human-readable detail (may be empty)
///   user_data – caller-provided opaque pointer
using ProgressCallback = void (*)(ProgressStage stage,
                                  float progress,
                                  const char *message,
                                  void *user_data);

/// RAII helper to invoke a progress callback with stage information.
class ProgressReporter {
public:
    ProgressReporter() = default;

    ProgressReporter(ProgressCallback cb, void *user_data,
                     ProgressStage stage)
        : cb_(cb), user_data_(user_data), stage_(stage) {}

    /// Emit a progress update.  No-op if no callback is set.
    void report(float progress, const char *message = "") const {
        if (cb_) {
            cb_(stage_, progress, message, user_data_);
        }
    }

    /// Returns true if a callback is installed.
    bool has_callback() const { return cb_ != nullptr; }

private:
    ProgressCallback cb_ = nullptr;
    void *user_data_ = nullptr;
    ProgressStage stage_ = ProgressStage::END_TO_END;
};

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_COMMON_PROGRESS_H
