#ifndef QWEN3_SPEECH_TTS_TTS_STREAM_SESSION_H
#define QWEN3_SPEECH_TTS_TTS_STREAM_SESSION_H

#include "qwen3_speech/tts.h"
#include "qwen3_speech/stream.h"
#include "qwen3_speech/model_manifest.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace qwen3_speech {

class TTSPipelineModel;

/// Concrete TTSStreamSession implementation.
///
/// Runs synthesis in a background thread and provides a pull-based event
/// interface for streaming audio chunks.
///
/// Thread-safety: thread-confined for pull_event/cancel; the background
/// worker is internal.
class TTSStreamSessionImpl final : public TTSStreamSession {
public:
    explicit TTSStreamSessionImpl(TTSPipelineModel &model);
    ~TTSStreamSessionImpl() override;

    TTSStreamSessionImpl(const TTSStreamSessionImpl &) = delete;
    TTSStreamSessionImpl &operator=(const TTSStreamSessionImpl &) = delete;

    // -- TTSStreamSession interface --
    Status start(const std::string &text, const TTSParams &params) override;
    Result<qwen3_speech_event_t> pull_event() override;
    Status cancel() override;

private:
    void worker_loop(const std::string text, TTSParams params);

    TTSPipelineModel &model_;

    std::mutex mutex_;
    std::condition_variable cond_;
    std::queue<qwen3_speech_event_t> events_;
    std::thread worker_;
    std::atomic<bool> cancelled_{false};
    std::atomic<bool> finished_{false};

    // Storage for event data that must outlive the event struct.
    std::deque<std::vector<float>> audio_chunks_;
    std::string error_message_;
};

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_TTS_TTS_STREAM_SESSION_H
