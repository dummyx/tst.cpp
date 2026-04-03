#include "asr_stream_session.h"
#include "asr_pipeline.h"
#include "common/logging.h"

#include <algorithm>

namespace qwen3_speech {

namespace {

std::vector<int32_t> build_decoder_prompt_tokens_for_stream(
    const ASRParams &params,
    const TextDecoderConfig &decoder_config) {
    std::vector<int32_t> tokens;
    tokens.push_back(decoder_config.bos_token_id);
    if (!params.language.empty()) {
        for (unsigned char ch : params.language) {
            tokens.push_back(1000 + static_cast<int32_t>(ch));
        }
    }
    tokens.push_back(params.detect_language ? 2001 : 2000);
    tokens.push_back(std::max(1, params.beam_size) + 3000);
    return tokens;
}

DecoderParams build_decoder_params_for_stream(const ASRParams &params) {
    DecoderParams dec_params;
    dec_params.beam_size = params.beam_size;
    dec_params.temperature = params.temperature;
    dec_params.language = params.language;
    dec_params.detect_language_only = params.detect_language;
    return dec_params;
}

} // namespace

ASRStreamSessionImpl::ASRStreamSessionImpl(ASRPipelineModel &model)
    : model_(model) {}

ASRStreamSessionImpl::~ASRStreamSessionImpl() = default;

Status ASRStreamSessionImpl::start(const ASRParams &params) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (started_) {
        return Status(QWEN3_SPEECH_STATUS_ALREADY_IN_PROGRESS,
                      "asr_stream: session already started");
    }

    params_ = params;
    started_ = true;
    flushed_ = false;
    cancelled_.store(false, std::memory_order_relaxed);
    pending_audio_.clear();
    pending_audio_offset_ = 0;
    prompt_tokens_ = build_decoder_prompt_tokens_for_stream(params, model_.text_decoder().config());
    decoder_state_ = TextDecoderStreamState{};
    auto decoder_status = model_.text_decoder().start_stream(
        build_decoder_params_for_stream(params),
        &decoder_state_);
    if (!decoder_status.is_ok()) {
        return decoder_status;
    }
    partial_emit_stride_samples_ = static_cast<size_t>(std::max(1, model_.manifest().sample_rate / 2));
    next_partial_target_samples_ = partial_emit_stride_samples_;
    total_received_samples_ = 0;
    last_partial_text_.clear();
    prompt_injected_ = false;
    event_strings_.clear();

    enqueue_event(QWEN3_SPEECH_EVENT_STARTED);
    return Status::ok();
}

Status ASRStreamSessionImpl::push_audio(const float *samples, size_t count) {
    if (!samples || count == 0) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "asr_stream: null or empty samples");
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (!started_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "asr_stream: not started");
    }
    if (flushed_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "asr_stream: already flushed");
    }
    if (cancelled_.load(std::memory_order_relaxed)) {
        return Status(QWEN3_SPEECH_STATUS_CANCELLED,
                      "asr_stream: session cancelled");
    }

    pending_audio_.insert(pending_audio_.end(), samples, samples + count);
    total_received_samples_ += count;

    auto process_status = process_pending_audio_locked(false);
    if (!process_status.is_ok()) {
        return process_status;
    }

    if (total_received_samples_ >= next_partial_target_samples_ &&
        !decoder_state_.language.empty()) {
        auto emit_status = emit_decode_event_locked(
            QWEN3_SPEECH_EVENT_PARTIAL_RESULT,
            std::min(0.99f,
                     static_cast<float>(next_partial_target_samples_) /
                     static_cast<float>(std::max<size_t>(1, total_received_samples_))));
        if (!emit_status.is_ok()) {
            return emit_status;
        }
        while (next_partial_target_samples_ <= total_received_samples_) {
            next_partial_target_samples_ += partial_emit_stride_samples_;
        }
    }

    return Status::ok();
}

Status ASRStreamSessionImpl::flush() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!started_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "asr_stream: not started");
    }
    if (flushed_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "asr_stream: already flushed");
    }

    flushed_ = true;

    auto process_status = process_pending_audio_locked(true);
    if (!process_status.is_ok()) {
        return process_status;
    }
    auto finalize_status = model_.text_decoder().finalize_stream(decoder_state_);
    if (!finalize_status.is_ok()) {
        return finalize_status;
    }
    auto final_status = emit_decode_event_locked(QWEN3_SPEECH_EVENT_FINAL_RESULT, 1.0f);
    if (!final_status.is_ok()) {
        return final_status;
    }
    enqueue_event(QWEN3_SPEECH_EVENT_UTTERANCE_BOUNDARY);
    enqueue_event(QWEN3_SPEECH_EVENT_FINISHED);
    return Status::ok();
}

Result<qwen3_speech_event_t> ASRStreamSessionImpl::pull_event() {
    std::unique_lock<std::mutex> lock(mutex_);
    if (events_.empty()) {
        if (flushed_) {
            return Status(QWEN3_SPEECH_STATUS_END_OF_STREAM,
                          "asr_stream: no more events");
        }
        // Block briefly for events to arrive.
        cond_.wait_for(lock, std::chrono::milliseconds(10));
    }

    if (!events_.empty()) {
        auto evt = events_.front();
        events_.pop();
        return evt;
    }

    // No event available yet.
    auto evt = qwen3_speech_event_default();
    evt.type = QWEN3_SPEECH_EVENT_NONE;
    return evt;
}

Status ASRStreamSessionImpl::cancel() {
    cancelled_.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> lock(mutex_);
    enqueue_event(QWEN3_SPEECH_EVENT_CANCELLED);
    return Status::ok();
}

Status ASRStreamSessionImpl::process_pending_audio_locked(bool final_chunk) {
    auto &mel = model_.mel_spectrogram();
    const auto &mel_cfg = mel.config();
    const size_t n_fft = static_cast<size_t>(std::max(1, mel_cfg.n_fft));
    const size_t hop = static_cast<size_t>(std::max(1, mel_cfg.hop_length));
    const size_t overlap = n_fft > hop ? (n_fft - hop) : 0U;

    auto pending_size = [&]() { return pending_audio_.size() - pending_audio_offset_; };

    while (pending_size() > 0) {
        size_t process_sample_count = 0;
        if (final_chunk) {
            process_sample_count = pending_size();
        } else {
            if (pending_size() < n_fft) {
                break;
            }
            const size_t frame_count = 1U + (pending_size() - n_fft) / hop;
            if (frame_count == 0) {
                break;
            }
            process_sample_count = frame_count * hop + overlap;
        }

        const auto chunk_begin = pending_audio_.begin() + static_cast<std::ptrdiff_t>(pending_audio_offset_);
        std::vector<float> chunk_samples(
            chunk_begin,
            chunk_begin + static_cast<std::ptrdiff_t>(process_sample_count));
        AudioBuffer audio(std::move(chunk_samples), model_.manifest().sample_rate, 1);

        auto mel_result = mel.compute(audio);
        if (!mel_result.is_ok()) {
            return mel_result.status();
        }

        const int32_t n_frames = mel.expected_frames(audio.sample_count());
        auto enc_result = model_.audio_encoder().encode(mel_result.value().data(), n_frames);
        if (!enc_result.is_ok()) {
            return enc_result.status();
        }

        const std::vector<int32_t> chunk_prompt_tokens = prompt_injected_
            ? std::vector<int32_t>{}
            : prompt_tokens_;
        auto injected_result = model_.audio_injection().prepare(enc_result.value(), chunk_prompt_tokens);
        if (!injected_result.is_ok()) {
            return injected_result.status();
        }
        auto decoder_status = model_.text_decoder().append_stream_input(decoder_state_,
                                                                        injected_result.value());
        if (!decoder_status.is_ok()) {
            return decoder_status;
        }
        prompt_injected_ = true;

        if (final_chunk) {
            pending_audio_.clear();
            pending_audio_offset_ = 0;
            break;
        }

        const size_t consumed = n_frames > 0 ? static_cast<size_t>(n_frames) * hop : 0U;
        if (consumed == 0 || consumed > pending_size()) {
            pending_audio_.clear();
            pending_audio_offset_ = 0;
            break;
        }
        pending_audio_offset_ += consumed;

        // Compact when the dead prefix exceeds half the buffer to bound memory.
        if (pending_audio_offset_ > pending_audio_.size() / 2) {
            pending_audio_.erase(pending_audio_.begin(),
                                 pending_audio_.begin() + static_cast<std::ptrdiff_t>(pending_audio_offset_));
            pending_audio_offset_ = 0;
        }
    }

    return Status::ok();
}

Status ASRStreamSessionImpl::emit_decode_event_locked(qwen3_speech_event_type_t type, float progress) {
    auto result = model_.text_decoder().current_stream_result(decoder_state_);
    if (!result.is_ok()) {
        return result.status();
    }

    const std::string &text = result.value().text;
    if (text.empty()) {
        return Status::ok();
    }
    if (type == QWEN3_SPEECH_EVENT_PARTIAL_RESULT && text == last_partial_text_) {
        return Status::ok();
    }

    if (type == QWEN3_SPEECH_EVENT_PARTIAL_RESULT) {
        last_partial_text_ = text;
    }
    enqueue_event(type, text, progress);
    return Status::ok();
}

void ASRStreamSessionImpl::enqueue_event(qwen3_speech_event_type_t type,
                                            const std::string &text,
                                            float progress) {
    auto evt = qwen3_speech_event_default();
    evt.type = type;
    evt.progress = progress;

    if (!text.empty()) {
        // evt.text points into event_strings_ storage.  The pointer is valid
        // for the lifetime of this session (std::deque preserves element
        // stability).  Callers must copy the string if they need it beyond
        // pull_event() / stream_destroy().
        event_strings_.push_back(text);
        evt.text = event_strings_.back().c_str();
    }

    events_.push(evt);
    cond_.notify_all();
}

} // namespace qwen3_speech
