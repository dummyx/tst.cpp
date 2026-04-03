#ifndef QWEN3_SPEECH_COMMON_CANCELLATION_H
#define QWEN3_SPEECH_COMMON_CANCELLATION_H

#include <atomic>
#include <cstdint>

namespace qwen3_speech {

/// Cooperative cancellation token.
///
/// A single producer (the caller) can request cancellation, and one or more
/// consumers (workers) can poll the token periodically.
///
/// Thread-safety: all methods are thread-safe.
class CancellationToken {
public:
    CancellationToken() = default;

    /// Request cancellation.  Idempotent.
    void cancel() {
        cancelled_.store(1, std::memory_order_release);
    }

    /// Returns true if cancellation has been requested.
    bool is_cancelled() const {
        return cancelled_.load(std::memory_order_acquire) != 0;
    }

    /// Reset the token so it can be reused.
    void reset() {
        cancelled_.store(0, std::memory_order_release);
    }

private:
    std::atomic<int32_t> cancelled_{0};
};

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_COMMON_CANCELLATION_H
