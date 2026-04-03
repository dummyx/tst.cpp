#ifndef QWEN3_SPEECH_ASR_REF_IMPL_STREAM_SESSION_H
#define QWEN3_SPEECH_ASR_REF_IMPL_STREAM_SESSION_H

#include "qwen3_speech/asr.h"
#include "qwen3_speech/stream.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <queue>
#include <string>
#include <vector>

namespace qwen3_speech {

class ASRPipelineModel;

class ReferenceAsrStreamSession final : public ASRStreamSession {
public:
    explicit ReferenceAsrStreamSession(ASRPipelineModel &model);
    ~ReferenceAsrStreamSession() override;

    ReferenceAsrStreamSession(const ReferenceAsrStreamSession &) = delete;
    ReferenceAsrStreamSession &operator=(const ReferenceAsrStreamSession &) = delete;

    Status start(const ASRParams &params) override;
    Status push_audio(const float *samples, size_t count) override;
    Status flush() override;
    Result<qwen3_speech_event_t> pull_event() override;
    Status cancel() override;

private:
    void enqueue_event(qwen3_speech_event_type_t type,
                       const std::string &text = std::string(),
                       const std::string &message = std::string(),
                       float progress = 0.0f);
    Status maybe_emit_partial_locked();
    Result<ASRResult> transcribe_buffer_locked() const;

    ASRPipelineModel &model_;

    mutable std::mutex mutex_;
    std::condition_variable cond_;
    std::queue<qwen3_speech_event_t> events_;
    std::deque<std::string> event_strings_;

    std::vector<float> rolling_audio_;
    ASRParams params_;
    bool started_ = false;
    bool flushed_ = false;
    std::atomic<bool> cancelled_{false};
    size_t partial_emit_stride_samples_ = 0;
    size_t next_partial_target_samples_ = 0;
    size_t max_window_samples_ = 0;
    std::string stable_text_;
    std::string previous_window_text_;
};

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_ASR_REF_IMPL_STREAM_SESSION_H
