#ifndef QWEN3_SPEECH_CLI_BACKEND_CLI_H
#define QWEN3_SPEECH_CLI_BACKEND_CLI_H

#include "qwen3_speech/backend.h"

#include <cctype>
#include <cstdio>
#include <string>
#include <vector>

static inline std::string qwen3_cli_trim(std::string value) {
    size_t start = 0;
    while (start < value.size() &&
           std::isspace(static_cast<unsigned char>(value[start])) != 0) {
        ++start;
    }
    size_t end = value.size();
    while (end > start &&
           std::isspace(static_cast<unsigned char>(value[end - 1])) != 0) {
        --end;
    }
    return value.substr(start, end - start);
}

static inline bool qwen3_cli_parse_backend_name(
    const std::string &name,
    qwen3_speech_backend_type_t &out_backend)
{
    if (name == "cpu") {
        out_backend = QWEN3_SPEECH_BACKEND_CPU;
        return true;
    }
    if (name == "ggml") {
        out_backend = QWEN3_SPEECH_BACKEND_GGML;
        return true;
    }
    if (name == "metal") {
        out_backend = QWEN3_SPEECH_BACKEND_METAL;
        return true;
    }
    if (name == "coreml") {
        out_backend = QWEN3_SPEECH_BACKEND_COREML;
        return true;
    }
    if (name == "cuda") {
        out_backend = QWEN3_SPEECH_BACKEND_CUDA;
        return true;
    }
    if (name == "vulkan") {
        out_backend = QWEN3_SPEECH_BACKEND_VULKAN;
        return true;
    }
    if (name == "onnx") {
        out_backend = QWEN3_SPEECH_BACKEND_ONNX;
        return true;
    }
    return false;
}

static inline bool qwen3_cli_apply_backend_list(
    const char *value,
    qwen3_speech_backend_config_t &config)
{
    if (!value || !value[0]) {
        std::fprintf(stderr, "Error: --backend requires a non-empty value\n");
        return false;
    }

    config.preferred_backend_count = 0;
    std::string list = value;
    size_t start = 0;
    while (start <= list.size()) {
        const size_t comma = list.find(',', start);
        std::string token = qwen3_cli_trim(
            list.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
        if (token.empty()) {
            std::fprintf(stderr, "Error: --backend contains an empty entry\n");
            return false;
        }
        if (config.preferred_backend_count >= QWEN3_SPEECH_BACKEND_PREFERENCE_MAX) {
            std::fprintf(stderr,
                         "Error: --backend exceeds max of %u entries\n",
                         QWEN3_SPEECH_BACKEND_PREFERENCE_MAX);
            return false;
        }

        qwen3_speech_backend_type_t backend;
        if (!qwen3_cli_parse_backend_name(token, backend)) {
            std::fprintf(stderr,
                         "Error: unknown backend '%s'. Supported: cpu,ggml,metal,coreml,cuda,vulkan,onnx\n",
                         token.c_str());
            return false;
        }

        config.preferred_backends[config.preferred_backend_count++] = backend;

        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }

    return true;
}

#endif /* QWEN3_SPEECH_CLI_BACKEND_CLI_H */
