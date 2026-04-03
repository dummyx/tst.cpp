#include "tts_stream_session.h"
#include "tts_pipeline.h"
#include "common/logging.h"
#include "common/cancellation.h"

#include <algorithm>

namespace qwen3_speech {

TTSStreamSessionImpl::TTSStreamSessionImpl(TTSPipelineModel &model)
    : model_(model) {}

TTSStreamSessionImpl::~TTSStreamSessionImpl() {
    cancel();
    if (worker_.joinable()) {
        worker_.join();
    }
}

Status TTSStreamSessionImpl::start(const std::string &text,
                                     const TTSParams &params) {
    if (text.empty()) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "tts_stream: text is empty");
    }

    if (worker_.joinable()) {
        return Status(QWEN3_SPEECH_STATUS_ALREADY_IN_PROGRESS,
                      "tts_stream: session already started");
    }

    cancelled_.store(false, std::memory_order_relaxed);
    finished_.store(false, std::memory_order_relaxed);

    // Emit a STARTED event synchronously.
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto evt = qwen3_speech_event_default();
        evt.type = QWEN3_SPEECH_EVENT_STARTED;
        events_.push(evt);
    }

    // Launch the worker thread.
    worker_ = std::thread(&TTSStreamSessionImpl::worker_loop, this, text, params);
    cond_.notify_all();

    return Status::ok();
}

Result<qwen3_speech_event_t> TTSStreamSessionImpl::pull_event() {
    std::unique_lock<std::mutex> lock(mutex_);
    cond_.wait(lock, [this]() {
        return !events_.empty() || finished_.load(std::memory_order_relaxed);
    });

    if (!events_.empty()) {
        auto evt = events_.front();
        events_.pop();
        return evt;
    }

    // No events and finished => end of stream.
    return Status(QWEN3_SPEECH_STATUS_END_OF_STREAM,
                  "tts_stream: no more events");
}

Status TTSStreamSessionImpl::cancel() {
    cancelled_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto evt = qwen3_speech_event_default();
        evt.type = QWEN3_SPEECH_EVENT_CANCELLED;
        events_.push(evt);
    }
    cond_.notify_all();
    return Status::ok();
}

void TTSStreamSessionImpl::worker_loop(const std::string text,
                                         TTSParams params) {
    auto prompt_result = model_.build_prompt_tokens(text, params);
    if (!prompt_result.is_ok()) {
        std::lock_guard<std::mutex> lock(mutex_);
        error_message_ = prompt_result.status().message();
        auto evt = qwen3_speech_event_default();
        evt.type = QWEN3_SPEECH_EVENT_FAILED;
        evt.message = error_message_.c_str();
        events_.push(evt);
        finished_.store(true, std::memory_order_release);
        cond_.notify_all();
        return;
    }

    TransformerGenerateParams gen_params;
    gen_params.temperature = params.temperature;
    gen_params.top_p = params.top_p;
    gen_params.top_k = params.top_k;
    gen_params.max_new_tokens = params.max_new_tokens;
    gen_params.seed = params.seed;
    gen_params.n_threads = params.n_threads;

    const SpeakerEmbedding *embed_ptr = params.speaker ? params.speaker.get() : nullptr;
    TransformerStreamState stream_state;
    auto start_status = model_.transformer().start_stream(
        prompt_result.value(), embed_ptr, gen_params, &stream_state);
    if (!start_status.is_ok()) {
        std::lock_guard<std::mutex> lock(mutex_);
        error_message_ = start_status.message();
        auto evt = qwen3_speech_event_default();
        evt.type = QWEN3_SPEECH_EVENT_FAILED;
        evt.message = error_message_.c_str();
        events_.push(evt);
        finished_.store(true, std::memory_order_release);
        cond_.notify_all();
        return;
    }

    const int32_t codes_per_chunk = std::max(1, model_.transformer().codes_per_frame() * 6);
    while (!cancelled_.load(std::memory_order_acquire) &&
           stream_state.produced_codes < stream_state.total_codes) {
        auto codes_result = model_.transformer().generate_next_chunk(stream_state, codes_per_chunk);
        if (!codes_result.is_ok()) {
            std::lock_guard<std::mutex> lock(mutex_);
            error_message_ = codes_result.status().message();
            auto evt = qwen3_speech_event_default();
            evt.type = QWEN3_SPEECH_EVENT_FAILED;
            evt.message = error_message_.c_str();
            events_.push(evt);
            finished_.store(true, std::memory_order_release);
            cond_.notify_all();
            return;
        }

        auto codes = codes_result.take_value();
        if (codes.empty()) {
            break;
        }

        auto audio_result = model_.vocoder().decode(codes);
        if (!audio_result.is_ok()) {
            std::lock_guard<std::mutex> lock(mutex_);
            error_message_ = audio_result.status().message();
            auto evt = qwen3_speech_event_default();
            evt.type = QWEN3_SPEECH_EVENT_FAILED;
            evt.message = error_message_.c_str();
            events_.push(evt);
            finished_.store(true, std::memory_order_release);
            cond_.notify_all();
            return;
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto audio = audio_result.take_value();
            audio_chunks_.push_back(std::move(audio.samples()));

            // NOTE: evt.audio_data points into audio_chunks_ storage.
            // The pointer remains valid until the session is destroyed
            // because std::deque preserves element stability on push_back.
            // Callers must copy the data if they need it beyond the next
            // pull_event() / stream_destroy() call.
            auto evt = qwen3_speech_event_default();
            evt.type = QWEN3_SPEECH_EVENT_AUDIO_CHUNK;
            evt.audio_data = audio_chunks_.back().data();
            evt.audio_sample_count = static_cast<uint32_t>(audio_chunks_.back().size());
            events_.push(evt);

            auto progress = qwen3_speech_event_default();
            progress.type = QWEN3_SPEECH_EVENT_PROGRESS;
            progress.progress = stream_state.total_codes <= 0
                ? 1.0f
                : static_cast<float>(stream_state.produced_codes) /
                  static_cast<float>(stream_state.total_codes);
            events_.push(progress);
        }
        cond_.notify_all();
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!cancelled_.load(std::memory_order_acquire)) {
            auto fin = qwen3_speech_event_default();
            fin.type = QWEN3_SPEECH_EVENT_FINISHED;
            events_.push(fin);
        }
        finished_.store(true, std::memory_order_release);
    }
    cond_.notify_all();
}

} // namespace qwen3_speech
