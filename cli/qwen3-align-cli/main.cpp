// qwen3-align-cli: Command-line interface for forced alignment.

#include "qwen3_speech/version.h"
#include "qwen3_speech/aligner.h"
#include "qwen3_speech/status.h"
#include "../common/backend_cli.h"
#include "common/audio_format.h"

#include <cstdio>
#include <cstdlib>
#include <string>

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s [options]\n"
        "\n"
        "Options:\n"
        "  -m, --manifest <path>   Path to aligner model manifest JSON\n"
        "  -i, --input <path>      Input WAV file path\n"
        "  -t, --text <text>       Transcript text to align\n"
        "  -l, --language <code>   Language code\n"
        "  --backend <list>        Comma-separated backend order (e.g. vulkan,cpu)\n"
        "  --no-fallback           Disable backend fallback\n"
        "  -h, --help              Show this help\n"
        "  -v, --version           Show version\n",
        prog);
}

int main(int argc, char *argv[]) {
    std::string manifest_path;
    std::string input_path;
    std::string text;
    std::string language;
    auto backend_config = qwen3_speech_backend_config_default();

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "-m" || arg == "--manifest") && i + 1 < argc) {
            manifest_path = argv[++i];
        } else if ((arg == "-i" || arg == "--input") && i + 1 < argc) {
            input_path = argv[++i];
        } else if ((arg == "-t" || arg == "--text") && i + 1 < argc) {
            text = argv[++i];
        } else if ((arg == "-l" || arg == "--language") && i + 1 < argc) {
            language = argv[++i];
        } else if (arg == "--backend" && i + 1 < argc) {
            if (!qwen3_cli_apply_backend_list(argv[++i], backend_config)) {
                return 1;
            }
        } else if (arg == "--no-fallback") {
            backend_config.allow_fallback = 0;
        } else if (arg == "-v" || arg == "--version") {
            printf("qwen3-align-cli %s\n", qwen3_speech_version());
            return 0;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (manifest_path.empty() || input_path.empty() || text.empty()) {
        fprintf(stderr, "Error: --manifest, --input, and --text are required\n");
        print_usage(argv[0]);
        return 1;
    }

    auto audio_result = qwen3_speech::wav_read(input_path);
    if (!audio_result.is_ok()) {
        fprintf(stderr, "Error: failed to read WAV: %s\n", audio_result.status().message().c_str());
        return 1;
    }

    qwen3_speech_aligner_model_t model = nullptr;
    qwen3_speech_status_t status = qwen3_speech_aligner_model_create_with_backend_config(
        manifest_path.c_str(), &backend_config, &model);
    if (status != QWEN3_SPEECH_STATUS_OK) {
        fprintf(stderr, "Error: failed to create aligner model: %s\n",
                qwen3_speech_status_string(status));
        return 1;
    }

    auto params = qwen3_speech_aligner_default_params();
    if (!language.empty()) {
        params.language = language.c_str();
    }

    auto audio = audio_result.take_value();
    auto c_audio = audio.as_c();
    qwen3_speech_alignment_result_t result{};
    status = qwen3_speech_aligner_align(model, &c_audio, text.c_str(), &params, &result);
    if (status != QWEN3_SPEECH_STATUS_OK) {
        fprintf(stderr, "Error: alignment failed: %s\n",
                qwen3_speech_status_string(status));
        qwen3_speech_aligner_model_destroy(model);
        return 1;
    }

    for (uint32_t i = 0; i < result.word_timing_count; ++i) {
        const auto &timing = result.word_timings[i];
        printf("%s\t%.3f\t%.3f\t%.2f\n",
               timing.word ? timing.word : "",
               timing.start_sec,
               timing.end_sec,
               timing.confidence);
    }

    qwen3_speech_alignment_result_free(&result);
    qwen3_speech_aligner_model_destroy(model);
    return 0;
}
