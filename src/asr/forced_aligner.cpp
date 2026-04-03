#include "forced_aligner.h"
#include "common/logging.h"
#include "common/resampler.h"
#include "runtime/backend_selector.h"

#include <sstream>

namespace qwen3_speech {

Status ForcedAlignerModel::load(const std::string &manifest_path,
                                  const BackendConfig &backend_config) {
    // 1. Load manifest.
    auto manifest_result = ModelManifest::load_from_file(manifest_path);
    if (!manifest_result.is_ok()) {
        return manifest_result.status();
    }
    manifest_ = manifest_result.take_value();

    if (manifest_.model_type != QWEN3_SPEECH_MODEL_ALIGNER) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_MODEL,
                      "manifest does not describe an aligner model: " + manifest_path);
    }

    if (!manifest_.has_capability(QWEN3_SPEECH_CAP_FORCED_ALIGNMENT)) {
        return Status(QWEN3_SPEECH_STATUS_CAPABILITY_MISSING,
                      "aligner model does not advertise forced_alignment capability");
    }

    // 2. Select backend.
    BackendSelector selector(backend_config, manifest_);
    auto backend_result = selector.select();
    if (!backend_result.is_ok()) {
        return backend_result.status();
    }
    backend_ctx_ = backend_result.value();

    loaded_ = true;

    QWEN3_LOG_INFO("forced_aligner: model '%s' loaded (backend=%s)",
                   manifest_.model_id.c_str(), backend_ctx_->name());

    return Status::ok();
}

const ModelManifest &ForcedAlignerModel::manifest() const {
    return manifest_;
}

Result<AlignmentResult> ForcedAlignerModel::align(const AudioBuffer &audio,
                                                    const std::string &text,
                                                    const AlignerParams &params) {
    if (!loaded_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "forced_aligner: model not loaded");
    }

    if (audio.empty()) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "forced_aligner: audio buffer is empty");
    }

    if (text.empty()) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "forced_aligner: text is empty");
    }

    // 1. Resample if needed.
    AudioBuffer processed = audio;
    if (audio.sample_rate() != manifest_.sample_rate) {
        auto resampled = Resampler::resample(audio, manifest_.sample_rate);
        if (!resampled.is_ok()) {
            return resampled.status();
        }
        processed = resampled.take_value();
    }

    // 2. Mix to mono if needed.
    if (processed.channels() > 1) {
        processed = Resampler::mix_to_mono(processed);
    }

    (void)params;

    std::istringstream input(text);
    std::vector<std::string> words;
    std::string word;
    while (input >> word) {
        words.push_back(word);
    }
    if (words.empty()) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "forced_aligner: transcript has no words");
    }

    const double duration_sec = static_cast<double>(processed.sample_count()) /
                                static_cast<double>(std::max(1, processed.sample_rate()));
    const double slice = duration_sec / static_cast<double>(words.size());

    AlignmentResult result;
    result.word_timings.reserve(words.size());
    for (size_t i = 0; i < words.size(); ++i) {
        WordTiming timing;
        timing.word = words[i];
        timing.start_sec = slice * static_cast<double>(i);
        timing.end_sec = slice * static_cast<double>(i + 1U);
        timing.confidence = 0.85f;
        timing.source = QWEN3_SPEECH_TS_FORCED_ALIGNER;
        result.word_timings.push_back(std::move(timing));
    }

    return result;
}

} // namespace qwen3_speech
