#include "adapter.h"

#include "qwen3_asr.h"
#include "text_normalization.h"

#include <cstdlib>
#include <filesystem>

namespace qwen3_speech {

namespace {

class ScopedEnvironmentOverride {
public:
    ScopedEnvironmentOverride(const char *name,
                              const char *value,
                              bool enabled)
        : name_(name), enabled_(enabled) {
        if (!enabled_) {
            return;
        }

        const char *existing = std::getenv(name_);
        if (existing) {
            had_old_value_ = true;
            old_value_ = existing;
        }

        set_value(value);
    }

    ~ScopedEnvironmentOverride() {
        if (!enabled_) {
            return;
        }
        if (had_old_value_) {
            set_value(old_value_.c_str());
        } else {
            clear_value();
        }
    }

private:
    void set_value(const char *value) {
#if defined(_WIN32)
        _putenv_s(name_, value);
#else
        setenv(name_, value, 1);
#endif
    }

    void clear_value() {
#if defined(_WIN32)
        _putenv_s(name_, "");
#else
        unsetenv(name_);
#endif
    }

    const char *name_ = nullptr;
    bool enabled_ = false;
    bool had_old_value_ = false;
    std::string old_value_;
};

bool should_force_cpu_backend(const BackendConfig &backend_config) {
    return !backend_config.allow_fallback &&
           backend_config.preference_order.size() == 1 &&
           backend_config.preference_order.front() == QWEN3_SPEECH_BACKEND_CPU;
}

} // namespace

ReferenceAsrAdapter::ReferenceAsrAdapter() = default;
ReferenceAsrAdapter::~ReferenceAsrAdapter() = default;

std::string ReferenceAsrAdapter::resolve_model_path(const ModelManifest &manifest,
                                                    const std::string &manifest_path) {
    for (const auto &artifact : manifest.artifacts) {
        const bool logical_match =
            artifact.logical_name == "decoder_stack" ||
            artifact.logical_name == "asr" ||
            artifact.logical_name == "model";
        const bool format_match = artifact.format == "gguf";
        const bool backend_match = artifact.backend_hint.empty() || artifact.backend_hint == "ggml";
        if (!logical_match || !format_match || !backend_match) {
            continue;
        }

        std::filesystem::path candidate = artifact.filename;
        if (!candidate.is_absolute()) {
            candidate = std::filesystem::path(manifest_path).parent_path() / candidate;
        }
        return candidate.string();
    }

    for (const auto &artifact : manifest.artifacts) {
        if (artifact.format != "gguf") {
            continue;
        }
        std::filesystem::path candidate = artifact.filename;
        if (!candidate.is_absolute()) {
            candidate = std::filesystem::path(manifest_path).parent_path() / candidate;
        }
        return candidate.string();
    }

    return {};
}

Status ReferenceAsrAdapter::load(const ModelManifest &manifest,
                                 const std::string &manifest_path,
                                 const BackendConfig &backend_config) {
    const std::string model_path = resolve_model_path(manifest, manifest_path);
    if (model_path.empty()) {
        return Status(QWEN3_SPEECH_STATUS_NOT_FOUND,
                      "reference_asr: no gguf artifact found in manifest");
    }

    force_cpu_backend_ = should_force_cpu_backend(backend_config);
    ScopedEnvironmentOverride disable_vulkan("GGML_DISABLE_VULKAN",
                                             "1",
                                             force_cpu_backend_);

    auto engine = std::make_unique<qwen3_asr::Qwen3ASR>();
    if (!engine->load_model(model_path)) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_MODEL,
                      "reference_asr: failed to load gguf model: " + engine->get_error());
    }

    engine_ = std::move(engine);
    loaded_ = true;
    return Status::ok();
}

Result<ASRResult> ReferenceAsrAdapter::transcribe(const AudioBuffer &audio,
                                                  const ASRParams &params) const {
    if (!loaded_ || !engine_) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "reference_asr: engine not loaded");
    }

    qwen3_asr::transcribe_params ref_params;
    ref_params.max_tokens = 1024;
    ref_params.language = params.language;
    ref_params.n_threads = params.n_threads > 0 ? params.n_threads : 4;
    ref_params.print_progress = false;
    ref_params.print_timing = false;

    auto ref_result = engine_->transcribe(audio.data(),
                                          static_cast<int>(audio.sample_count()),
                                          ref_params);
    if (!ref_result.success) {
        return Status(QWEN3_SPEECH_STATUS_ERROR,
                      "reference_asr: transcription failed: " + ref_result.error_msg);
    }

    const std::string detected_language = detect_reference_language(ref_result.text);
    const std::string transcript = strip_reference_language_prefix(ref_result.text);

    ASRResult result;
    result.language = !params.language.empty()
        ? params.language
        : (detected_language.empty() ? "und" : detected_language);
    result.text = params.detect_language ? std::string() : transcript;
    result.timestamp_source = QWEN3_SPEECH_TS_NONE;
    return result;
}

} // namespace qwen3_speech
