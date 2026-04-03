#ifndef QWEN3_SPEECH_ASR_ASR_STREAM_SESSION_H
#define QWEN3_SPEECH_ASR_ASR_STREAM_SESSION_H

#include "qwen3_speech/asr.h"
#include "qwen3_speech/stream.h"
#include "qwen3_speech/model_manifest.h"
#include "text_decoder.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <queue>
#include <string>
#include <vector>

namespace qwen3_speech {

class ASRPipelineModel;

/// Concrete ASRStreamSession implementation.
///
/// Accepts incremental audio via push_audio(), processes in chunks,
/// and provides partial and final results via pull_event().
///
/// Thread-safety: thread-confined for push/pull/cancel operations.
class ASRStreamSessionImpl final : public ASRStreamSession {
public:
    explicit ASRStreamSessionImpl(ASRPipelineModel &model);
    ~ASRStreamSessionImpl() override;

    ASRStreamSessionImpl(const ASRStreamSessionImpl &) = delete;
    ASRStreamSessionImpl &operator=(const ASRStreamSessionImpl &) = delete;

    // -- ASRStreamSession interface --
    Status start(const ASRParams &params) override;
    Status push_audio(const float *samples, size_t count) override;
    Status flush() override;
    Result<qwen3_speech_event_t> pull_event() override;
    Status cancel() override;

private:
    void enqueue_event(qwen3_speech_event_type_t type,
                       const std::string &text = "",
                       float progress = 0.0f);
    Status process_pending_audio_locked(bool final_chunk);
    Status emit_decode_event_locked(qwen3_speech_event_type_t type, float progress);

    ASRPipelineModel &model_;

    std::mutex mutex_;
    std::condition_variable cond_;
    std::queue<qwen3_speech_event_t> events_;

    std::vector<float> pending_audio_;
    size_t pending_audio_offset_ = 0;  // Logical start offset — avoids O(n) front-erase.
    std::vector<int32_t> prompt_tokens_;
    TextDecoderStreamState decoder_state_;
    ASRParams params_;
    bool started_ = false;
    bool flushed_ = false;
    bool prompt_injected_ = false;
    std::atomic<bool> cancelled_{false};
    size_t partial_emit_stride_samples_ = 0;
    size_t next_partial_target_samples_ = 0;
    size_t total_received_samples_ = 0;
    std::string last_partial_text_;

    // Storage for event string data.
    std::deque<std::string> event_strings_;
};

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_ASR_ASR_STREAM_SESSION_H
