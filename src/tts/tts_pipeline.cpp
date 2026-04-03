#include "tts_pipeline.h"
#include "common/logging.h"
#include "runtime/backend_selector.h"

namespace qwen3_speech {

TTSPipelineModel::TTSPipelineModel() = default;

TTSPipelineModel::~TTSPipelineModel() = default;

Status TTSPipelineModel::load(const std::string &manifest_path,
                                const BackendConfig &backend_config) {
    // 1. Load manifest.
    auto manifest_result = ModelManifest::load_from_file(manifest_path);
    if (!manifest_result.is_ok()) {
        return manifest_result.status();
    }
    manifest_ = manifest_result.take_value();

    if (manifest_.model_type != QWEN3_SPEECH_MODEL_TTS) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_MODEL,
                      "manifest does not describe a TTS model: " + manifest_path);
    }

    capabilities_ = manifest_.capabilities;

    // 2. Select backend.
    BackendSelector selector(backend_config, manifest_);
    auto backend_result = selector.select();
    if (!backend_result.is_ok()) {
        return backend_result.status();
    }
    backend_ctx_ = backend_result.value();

    QWEN3_LOG_INFO("tts_pipeline: selected backend '%s' for model '%s'",
                   backend_ctx_->name(), manifest_.model_id.c_str());

    // 3. Load pipeline components.
    auto tokenizer_status = Status::ok(); // tokenizer doesn't load weights yet
    auto speaker_status = speaker_encoder_.load(manifest_, backend_ctx_);
    auto transformer_status = transformer_.load(manifest_, backend_ctx_);
    auto vocoder_status = vocoder_.load(manifest_, backend_ctx_);

    if (!speaker_status.is_ok()) {
        QWEN3_LOG_WARN("tts_pipeline: speaker encoder not loaded: %s",
                       speaker_status.message().c_str());
    }
    if (!transformer_status.is_ok()) {
        QWEN3_LOG_WARN("tts_pipeline: transformer not loaded: %s",
                       transformer_status.message().c_str());
    }
    if (!vocoder_status.is_ok()) {
        QWEN3_LOG_WARN("tts_pipeline: vocoder not loaded: %s",
                       vocoder_status.message().c_str());
    }

    loaded_ = true;

    QWEN3_LOG_INFO("tts_pipeline: model '%s' loaded (caps=0x%llx)",
                   manifest_.model_id.c_str(),
                   (unsigned long long)capabilities_);

    return Status::ok();
}

const ModelManifest &TTSPipelineModel::manifest() const {
    return manifest_;
}

qwen3_speech_model_caps_t TTSPipelineModel::capabilities() const {
    return capabilities_;
}

Result<std::vector<int32_t>> TTSPipelineModel::build_prompt_tokens(
    const std::string &text,
    const TTSParams &params) {
    if (!loaded_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "tts_pipeline: model not loaded");
    }
    if (text.empty()) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "tts_pipeline: text is empty");
    }

    // 1. Build prompt.
    auto prompt_result = prompt_builder_.build(text, params, manifest_);
    if (!prompt_result.is_ok()) {
        return prompt_result.status();
    }
    std::vector<int32_t> prompt_tokens = prompt_result.take_value();

    auto text_tokens = tokenizer_.encode(text, params.language);
    if (text_tokens.is_ok() && !text_tokens.value().empty()) {
        prompt_tokens.insert(prompt_tokens.end(),
                             text_tokens.value().begin(),
                             text_tokens.value().end());
    } else {
        for (unsigned char ch : text) {
            prompt_tokens.push_back(1000 + static_cast<int32_t>(ch));
        }
    }

    return prompt_tokens;
}

Result<AudioBuffer> TTSPipelineModel::synthesize(const std::string &text,
                                                    const TTSParams &params) {
    auto prompt_result = build_prompt_tokens(text, params);
    if (!prompt_result.is_ok()) {
        return prompt_result.status();
    }
    std::vector<int32_t> prompt_tokens = prompt_result.take_value();

    // 2. Generate speech codes.
    TransformerGenerateParams gen_params;
    gen_params.temperature = params.temperature;
    gen_params.top_p = params.top_p;
    gen_params.top_k = params.top_k;
    gen_params.max_new_tokens = params.max_new_tokens;
    gen_params.seed = params.seed;
    gen_params.n_threads = params.n_threads;

    const SpeakerEmbedding *embed_ptr = params.speaker ? params.speaker.get() : nullptr;
    auto codes_result = transformer_.generate(prompt_tokens, embed_ptr, gen_params);
    if (!codes_result.is_ok()) {
        return codes_result.status();
    }

    // 3. Decode speech codes to waveform.
    auto audio_result = vocoder_.decode(codes_result.value());
    if (!audio_result.is_ok()) {
        return audio_result.status();
    }

    return audio_result;
}

Result<SpeakerEmbedding> TTSPipelineModel::extract_speaker(
    const AudioBuffer &audio) {
    if (!loaded_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "tts_pipeline: model not loaded");
    }

    if (!manifest_.has_capability(QWEN3_SPEECH_CAP_SPEAKER_EMBED_EXTRACT)) {
        return Status(QWEN3_SPEECH_STATUS_CAPABILITY_MISSING,
                      "tts_pipeline: speaker embedding extraction not available");
    }

    return speaker_encoder_.extract(audio);
}

} // namespace qwen3_speech
