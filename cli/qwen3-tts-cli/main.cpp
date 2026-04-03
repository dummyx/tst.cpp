// qwen3-tts-cli: Command-line interface for Qwen3 TTS synthesis.
//
// This is an adapter over the library. It must not introduce functionality
// that does not exist in the library.

#include "qwen3_speech/version.h"
#include "qwen3_speech/tts.h"
#include "qwen3_speech/status.h"
#include "../common/backend_cli.h"
#include "common/audio_format.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s [options]\n"
        "\n"
        "Options:\n"
        "  -m, --manifest <path>   Path to model manifest JSON\n"
        "  -t, --text <text>       Text to synthesize\n"
        "  -o, --output <path>     Output WAV file path\n"
        "  -l, --language <code>   Language code (default: zh)\n"
        "  --backend <list>        Comma-separated backend order (e.g. vulkan,cpu)\n"
        "  --no-fallback           Disable backend fallback\n"
        "  --seed <int>            Random seed (-1 = random)\n"
        "  -h, --help              Show this help\n"
        "  -v, --version           Show version\n",
        prog);
}

int main(int argc, char *argv[]) {
    std::string manifest_path;
    std::string text;
    std::string output_path = "output.wav";
    std::string language = "zh";
    int32_t seed = -1;
    auto backend_config = qwen3_speech_backend_config_default();

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "-m" || arg == "--manifest") && i + 1 < argc) {
            manifest_path = argv[++i];
        } else if ((arg == "-t" || arg == "--text") && i + 1 < argc) {
            text = argv[++i];
        } else if ((arg == "-o" || arg == "--output") && i + 1 < argc) {
            output_path = argv[++i];
        } else if ((arg == "-l" || arg == "--language") && i + 1 < argc) {
            language = argv[++i];
        } else if (arg == "--backend" && i + 1 < argc) {
            if (!qwen3_cli_apply_backend_list(argv[++i], backend_config)) {
                return 1;
            }
        } else if (arg == "--no-fallback") {
            backend_config.allow_fallback = 0;
        } else if (arg == "--seed" && i + 1 < argc) {
            seed = std::atoi(argv[++i]);
        } else if (arg == "-v" || arg == "--version") {
            printf("qwen3-tts-cli %s\n", qwen3_speech_version());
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

    if (manifest_path.empty() || text.empty()) {
        fprintf(stderr, "Error: --manifest and --text are required\n");
        print_usage(argv[0]);
        return 1;
    }

    // Create model.
    qwen3_speech_tts_model_t model = nullptr;
    qwen3_speech_status_t status = qwen3_speech_tts_model_create_with_backend_config(
        manifest_path.c_str(), &backend_config, &model);
    if (status != QWEN3_SPEECH_STATUS_OK) {
        fprintf(stderr, "Error: failed to create TTS model: %s\n",
                qwen3_speech_status_string(status));
        return 1;
    }

    // Synthesize.
    auto params = qwen3_speech_tts_default_params();
    params.language = language.c_str();
    params.seed = seed;

    qwen3_speech_audio_buffer_t audio = {};
    status = qwen3_speech_tts_synthesize(model, text.c_str(), &params, &audio);
    if (status != QWEN3_SPEECH_STATUS_OK) {
        fprintf(stderr, "Error: synthesis failed: %s\n",
                qwen3_speech_status_string(status));
        qwen3_speech_tts_model_destroy(model);
        return 1;
    }

    qwen3_speech::AudioBuffer owned_audio(
        std::vector<float>(audio.data, audio.data + audio.sample_count),
        audio.sample_rate,
        audio.channels);
    auto write_status = qwen3_speech::wav_write(output_path, owned_audio);
    if (!write_status.is_ok()) {
        fprintf(stderr, "Error: failed to write WAV: %s\n", write_status.message().c_str());
        qwen3_speech_tts_model_destroy(model);
        return 1;
    }

    printf("Synthesized %zu samples (%d Hz, %d channels) -> %s\n",
           audio.sample_count, audio.sample_rate, audio.channels, output_path.c_str());

    qwen3_speech_tts_model_destroy(model);
    return 0;
}
