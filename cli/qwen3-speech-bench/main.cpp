// qwen3-speech-bench: Performance benchmarking tool for Qwen3 Speech.

#include "qwen3_speech/version.h"
#include "qwen3_speech/tts.h"
#include "qwen3_speech/asr.h"
#include "qwen3_speech/status.h"
#include "../common/backend_cli.h"
#include "common/audio_format.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s --mode <tts|asr> --manifest <path> [--text <text>] [--input <wav>] [--backend <list>] [--no-fallback] [--iterations <n>]\n",
        prog);
}

int main(int argc, char *argv[]) {
    std::string mode;
    std::string manifest_path;
    std::string text;
    std::string input_path;
    int iterations = 5;
    auto backend_config = qwen3_speech_backend_config_default();

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if ((arg == "-m" || arg == "--manifest") && i + 1 < argc) {
            manifest_path = argv[++i];
        } else if ((arg == "-t" || arg == "--text") && i + 1 < argc) {
            text = argv[++i];
        } else if ((arg == "-i" || arg == "--input") && i + 1 < argc) {
            input_path = argv[++i];
        } else if (arg == "--backend" && i + 1 < argc) {
            if (!qwen3_cli_apply_backend_list(argv[++i], backend_config)) {
                return 1;
            }
        } else if (arg == "--no-fallback") {
            backend_config.allow_fallback = 0;
        } else if (arg == "--iterations" && i + 1 < argc) {
            iterations = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "-v" || arg == "--version") {
            printf("qwen3-speech-bench %s\n", qwen3_speech_version());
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

    if (mode.empty() || manifest_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    if (mode == "tts") {
        if (text.empty()) {
            fprintf(stderr, "Error: --text is required for TTS benchmark\n");
            return 1;
        }

        qwen3_speech_tts_model_t model = nullptr;
        auto status = qwen3_speech_tts_model_create_with_backend_config(
            manifest_path.c_str(), &backend_config, &model);
        if (status != QWEN3_SPEECH_STATUS_OK) {
            fprintf(stderr, "Error: failed to create TTS model: %s\n", qwen3_speech_status_string(status));
            return 1;
        }

        auto params = qwen3_speech_tts_default_params();
        double total_ms = 0.0;
        for (int i = 0; i < iterations; ++i) {
            qwen3_speech_audio_buffer_t audio{};
            auto start = std::chrono::steady_clock::now();
            status = qwen3_speech_tts_synthesize(model, text.c_str(), &params, &audio);
            auto end = std::chrono::steady_clock::now();
            if (status != QWEN3_SPEECH_STATUS_OK) {
                fprintf(stderr, "Error: synthesis failed: %s\n", qwen3_speech_status_string(status));
                qwen3_speech_tts_model_destroy(model);
                return 1;
            }
            total_ms += std::chrono::duration<double, std::milli>(end - start).count();
        }

        printf("mode=tts iterations=%d avg_ms=%.3f\n", iterations, total_ms / iterations);
        qwen3_speech_tts_model_destroy(model);
        return 0;
    }

    if (mode == "asr") {
        if (input_path.empty()) {
            fprintf(stderr, "Error: --input is required for ASR benchmark\n");
            return 1;
        }

        auto audio_result = qwen3_speech::wav_read(input_path);
        if (!audio_result.is_ok()) {
            fprintf(stderr, "Error: failed to read WAV: %s\n", audio_result.status().message().c_str());
            return 1;
        }

        qwen3_speech_asr_model_t model = nullptr;
        auto status = qwen3_speech_asr_model_create_with_backend_config(
            manifest_path.c_str(), &backend_config, &model);
        if (status != QWEN3_SPEECH_STATUS_OK) {
            fprintf(stderr, "Error: failed to create ASR model: %s\n", qwen3_speech_status_string(status));
            return 1;
        }

        auto audio = audio_result.take_value();
        auto c_audio = audio.as_c();
        auto params = qwen3_speech_asr_default_params();
        double total_ms = 0.0;
        for (int i = 0; i < iterations; ++i) {
            auto result = qwen3_speech_asr_result_default();
            auto start = std::chrono::steady_clock::now();
            status = qwen3_speech_asr_transcribe(model, &c_audio, &params, &result);
            auto end = std::chrono::steady_clock::now();
            if (status != QWEN3_SPEECH_STATUS_OK) {
                fprintf(stderr, "Error: transcription failed: %s\n", qwen3_speech_status_string(status));
                qwen3_speech_asr_model_destroy(model);
                return 1;
            }
            total_ms += std::chrono::duration<double, std::milli>(end - start).count();
            qwen3_speech_asr_result_free(&result);
        }

        printf("mode=asr iterations=%d avg_ms=%.3f\n", iterations, total_ms / iterations);
        qwen3_speech_asr_model_destroy(model);
        return 0;
    }

    fprintf(stderr, "Error: unsupported mode '%s'\n", mode.c_str());
    return 1;
}
