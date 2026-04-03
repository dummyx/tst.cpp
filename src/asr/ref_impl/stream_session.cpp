#include "stream_session.h"

#include "asr/asr_pipeline.h"
#include "stream_text_assembly.h"

#include <algorithm>
#include <chrono>

namespace qwen3_speech {

ReferenceAsrStreamSession::ReferenceAsrStreamSession(ASRPipelineModel &model)
    : model_(model) {}

ReferenceAsrStreamSession::~ReferenceAsrStreamSession() = default;

Status ReferenceAsrStreamSession::start(const ASRParams &params) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (started_) {
        return Status(QWEN3_SPEECH_STATUS_ALREADY_IN_PROGRESS,
                      "reference_asr_stream: session already started");
    }
    if (params.detect_language) {
        return Status(QWEN3_SPEECH_STATUS_NOT_SUPPORTED,
                      "reference_asr_stream: detect_language mode is not supported for streaming");
    }

    params_ = params;
    started_ = true;
    flushed_ = false;
    cancelled_.store(false, std::memory_order_relaxed);
    rolling_audio_.clear();
    event_strings_.clear();
    stable_text_.clear();
    previous_window_text_.clear();
    partial_emit_stride_samples_ =
        static_cast<size_t>(std::max(1, model_.manifest().sample_rate / 2));
    next_partial_target_samples_ = partial_emit_stride_samples_;
    max_window_samples_ =
        static_cast<size_t>(std::max(1, model_.manifest().sample_rate) * 30);

    enqueue_event(QWEN3_SPEECH_EVENT_STARTED);
    return Status::ok();
}

Status ReferenceAsrStreamSession::push_audio(const float *samples, size_t count) {
    if (!samples || count == 0) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "reference_asr_stream: null or empty samples");
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (!started_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "reference_asr_stream: not started");
    }
    if (flushed_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "reference_asr_stream: already flushed");
    }
    if (cancelled_.load(std::memory_order_relaxed)) {
        return Status(QWEN3_SPEECH_STATUS_CANCELLED,
                      "reference_asr_stream: session cancelled");
    }

    rolling_audio_.insert(rolling_audio_.end(), samples, samples + count);
    if (rolling_audio_.size() > max_window_samples_) {
        const size_t trim = rolling_audio_.size() - max_window_samples_;
        rolling_audio_.erase(rolling_audio_.begin(),
                             rolling_audio_.begin() + static_cast<std::ptrdiff_t>(trim));
    }
    return maybe_emit_partial_locked();
}

Status ReferenceAsrStreamSession::flush() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!started_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "reference_asr_stream: not started");
    }
    if (flushed_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "reference_asr_stream: already flushed");
    }

    flushed_ = true;
    auto final_result = transcribe_buffer_locked();
    if (!final_result.is_ok()) {
        return final_result.status();
    }

    const std::string final_text =
        merge_text_with_overlap(stable_text_, final_result.value().text);
    enqueue_event(QWEN3_SPEECH_EVENT_FINAL_RESULT,
                  final_text,
                  std::string(),
                  1.0f);
    enqueue_event(QWEN3_SPEECH_EVENT_UTTERANCE_BOUNDARY);
    enqueue_event(QWEN3_SPEECH_EVENT_FINISHED);
    return Status::ok();
}

Result<qwen3_speech_event_t> ReferenceAsrStreamSession::pull_event() {
    std::unique_lock<std::mutex> lock(mutex_);
    if (events_.empty()) {
        if (flushed_) {
            return Status(QWEN3_SPEECH_STATUS_END_OF_STREAM,
                          "reference_asr_stream: no more events");
        }
        cond_.wait_for(lock, std::chrono::milliseconds(10));
    }

    if (!events_.empty()) {
        auto evt = events_.front();
        events_.pop();
        return evt;
    }

    auto evt = qwen3_speech_event_default();
    evt.type = QWEN3_SPEECH_EVENT_NONE;
    return evt;
}

Status ReferenceAsrStreamSession::cancel() {
    cancelled_.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> lock(mutex_);
    enqueue_event(QWEN3_SPEECH_EVENT_CANCELLED);
    return Status::ok();
}

void ReferenceAsrStreamSession::enqueue_event(qwen3_speech_event_type_t type,
                                              const std::string &text,
                                              const std::string &message,
                                              float progress) {
    auto evt = qwen3_speech_event_default();
    evt.type = type;
    evt.progress = progress;

    if (!text.empty()) {
        event_strings_.push_back(text);
        evt.text = event_strings_.back().c_str();
    }
    if (!message.empty()) {
        event_strings_.push_back(message);
        evt.message = event_strings_.back().c_str();
    }

    events_.push(evt);
    cond_.notify_all();
}

Status ReferenceAsrStreamSession::maybe_emit_partial_locked() {
    if (rolling_audio_.size() < next_partial_target_samples_) {
        return Status::ok();
    }

    auto partial_result = transcribe_buffer_locked();
    if (!partial_result.is_ok()) {
        enqueue_event(QWEN3_SPEECH_EVENT_WARNING,
                      std::string(),
                      partial_result.status().message(),
                      std::min(0.99f,
                               static_cast<float>(next_partial_target_samples_) /
                               static_cast<float>(std::max<size_t>(1, rolling_audio_.size()))));
    } else if (!partial_result.value().text.empty()) {
        const std::string stable_increment =
            common_prefix_text(previous_window_text_, partial_result.value().text);
        if (!stable_increment.empty()) {
            stable_text_ = merge_text_with_overlap(stable_text_, stable_increment);
        }
        previous_window_text_ = partial_result.value().text;
        const std::string assembled_partial =
            merge_text_with_overlap(stable_text_, partial_result.value().text);
        enqueue_event(QWEN3_SPEECH_EVENT_PARTIAL_RESULT,
                      assembled_partial,
                      std::string(),
                      std::min(0.99f,
                               static_cast<float>(next_partial_target_samples_) /
                               static_cast<float>(std::max<size_t>(1, rolling_audio_.size()))));
    }

    next_partial_target_samples_ = rolling_audio_.size() + partial_emit_stride_samples_;
    return Status::ok();
}

Result<ASRResult> ReferenceAsrStreamSession::transcribe_buffer_locked() const {
    if (rolling_audio_.empty()) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "reference_asr_stream: audio buffer is empty");
    }

    AudioBuffer audio(rolling_audio_, model_.manifest().sample_rate, 1);
    return model_.transcribe(audio, params_);
}

} // namespace qwen3_speech
