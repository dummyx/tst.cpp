#include "asr_pipeline.h"
#include "common/logging.h"
#include "common/resampler.h"
#include "common/safe_parse.h"
#include "runtime/backend_selector.h"

namespace qwen3_speech {

namespace {

std::vector<int32_t> build_decoder_prompt_tokens(const ASRParams &params,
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

} // namespace

ASRPipelineModel::ASRPipelineModel() = default;

ASRPipelineModel::~ASRPipelineModel() = default;

Status ASRPipelineModel::load(const std::string &manifest_path,
                                const BackendConfig &backend_config) {
    manifest_path_ = manifest_path;

    // 1. Load manifest.
    auto manifest_result = ModelManifest::load_from_file(manifest_path);
    if (!manifest_result.is_ok()) {
        return manifest_result.status();
    }
    manifest_ = manifest_result.take_value();

    if (manifest_.model_type != QWEN3_SPEECH_MODEL_ASR) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_MODEL,
                      "manifest does not describe an ASR model: " + manifest_path);
    }

    capabilities_ = manifest_.capabilities;

    // 2. Configure mel spectrogram from manifest metadata.
    MelSpectrogramConfig mel_config;
    mel_config.sample_rate = manifest_.sample_rate;
    auto it_nfft = manifest_.metadata.find("n_fft");
    if (it_nfft != manifest_.metadata.end()) {
        mel_config.n_fft = safe_stoi_range(it_nfft->second, 2, 65536, mel_config.n_fft);
    }
    auto it_hop = manifest_.metadata.find("hop_length");
    if (it_hop != manifest_.metadata.end()) {
        mel_config.hop_length = safe_stoi_range(it_hop->second, 1, 65536, mel_config.hop_length);
    }
    auto it_mels = manifest_.metadata.find("n_mels");
    if (it_mels != manifest_.metadata.end()) {
        mel_config.n_mels = safe_stoi_range(it_mels->second, 1, 4096, mel_config.n_mels);
    }
    mel_ = std::make_unique<MelSpectrogram>(mel_config);

    // 3. Select backend.
    BackendSelector selector(backend_config, manifest_);
    auto backend_result = selector.select();
    if (!backend_result.is_ok()) {
        return backend_result.status();
    }
    backend_ctx_ = backend_result.value();

    QWEN3_LOG_INFO("asr_pipeline: selected backend '%s' for model '%s'",
                   backend_ctx_->name(), manifest_.model_id.c_str());

    // 4. Load real GGUF path when the manifest carries a compatible artifact.
    auto reference_status = reference_asr_.load(manifest_, manifest_path_, backend_config);

    if (reference_status.is_ok()) {
        capabilities_ &= ~QWEN3_SPEECH_CAP_TIMESTAMPS;
        QWEN3_LOG_INFO("asr_pipeline: real gguf path enabled for model '%s'",
                       manifest_.model_id.c_str());
        loaded_ = true;
        QWEN3_LOG_INFO("asr_pipeline: model '%s' loaded (caps=0x%llx)",
                       manifest_.model_id.c_str(),
                       (unsigned long long)capabilities_);
        return Status::ok();
    }

    QWEN3_LOG_INFO("asr_pipeline: real gguf path not active: %s",
                   reference_status.message().c_str());

    // 5. Load the stage-based fallback implementation.
    auto encoder_status = encoder_.load(manifest_, backend_ctx_);
    if (!encoder_status.is_ok()) {
        return encoder_status;
    }
    auto decoder_status = decoder_.load(manifest_, backend_ctx_);
    if (!decoder_status.is_ok()) {
        return decoder_status;
    }
    auto injection_status = injection_.load(manifest_, backend_ctx_);
    if (!injection_status.is_ok()) {
        return injection_status;
    }

    loaded_ = true;

    QWEN3_LOG_INFO("asr_pipeline: model '%s' loaded (caps=0x%llx)",
                   manifest_.model_id.c_str(),
                   (unsigned long long)capabilities_);

    return Status::ok();
}

const ModelManifest &ASRPipelineModel::manifest() const {
    return manifest_;
}

qwen3_speech_model_caps_t ASRPipelineModel::capabilities() const {
    return capabilities_;
}

Result<ASRResult> ASRPipelineModel::transcribe(const AudioBuffer &audio,
                                                 const ASRParams &params) {
    if (!loaded_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "asr_pipeline: model not loaded");
    }

    if (audio.empty()) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "asr_pipeline: audio buffer is empty");
    }

    // 1. Resample to the model's expected sample rate if needed.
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

    if (reference_asr_.is_loaded()) {
        return reference_asr_.transcribe(processed, params);
    }

    // 3. Compute mel spectrogram.
    auto mel_result = mel_->compute(processed);
    if (!mel_result.is_ok()) {
        return mel_result.status();
    }

    // 4. Audio encoding.
    int32_t n_frames = mel_->expected_frames(processed.sample_count());
    auto enc_result = encoder_.encode(mel_result.value().data(), n_frames);
    if (!enc_result.is_ok()) {
        return enc_result.status();
    }

    // 5. Inject audio/text context into the decoder space.
    const auto prompt_tokens = build_decoder_prompt_tokens(params, decoder_.config());
    auto injected_result = injection_.prepare(enc_result.value(), prompt_tokens);
    if (!injected_result.is_ok()) {
        return injected_result.status();
    }

    // 6. Text decoding.
    DecoderParams dec_params;
    dec_params.beam_size = params.beam_size;
    dec_params.temperature = params.temperature;
    dec_params.language = params.language;
    dec_params.detect_language_only = params.detect_language;

    return decoder_.decode(injected_result.value(), dec_params);
}

} // namespace qwen3_speech
