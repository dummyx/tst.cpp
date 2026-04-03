#include "qwen3_speech/version.h"
#include "qwen3_speech/status.h"
#include "qwen3_speech/backend.h"

#include <cstring>

/* ── Version ─────────────────────────────────────────────────────────────── */

extern "C" const char *qwen3_speech_version(void) {
    return QWEN3_SPEECH_VERSION_STRING;
}

/* ── Status ──────────────────────────────────────────────────────────────── */

extern "C" const char *qwen3_speech_status_string(qwen3_speech_status_t status) {
    switch (status) {
        case QWEN3_SPEECH_STATUS_OK:                  return "ok";
        case QWEN3_SPEECH_STATUS_ERROR:               return "error";
        case QWEN3_SPEECH_STATUS_INVALID_ARGUMENT:    return "invalid argument";
        case QWEN3_SPEECH_STATUS_NOT_FOUND:           return "not found";
        case QWEN3_SPEECH_STATUS_NOT_SUPPORTED:       return "not supported";
        case QWEN3_SPEECH_STATUS_OUT_OF_MEMORY:       return "out of memory";
        case QWEN3_SPEECH_STATUS_IO_ERROR:            return "I/O error";
        case QWEN3_SPEECH_STATUS_INVALID_MODEL:       return "invalid model";
        case QWEN3_SPEECH_STATUS_BACKEND_ERROR:       return "backend error";
        case QWEN3_SPEECH_STATUS_CANCELLED:           return "cancelled";
        case QWEN3_SPEECH_STATUS_ALREADY_IN_PROGRESS: return "already in progress";
        case QWEN3_SPEECH_STATUS_END_OF_STREAM:       return "end of stream";
        case QWEN3_SPEECH_STATUS_CAPABILITY_MISSING:  return "capability missing";
    }
    return "unknown status";
}

/* ── Per-handle last error ───────────────────────────────────────────────── */

static thread_local std::string g_last_error;

extern "C" const char *qwen3_speech_last_error(void) {
    return g_last_error.empty() ? nullptr : g_last_error.c_str();
}

static void set_last_error(const char *msg) {
    g_last_error = msg ? msg : "";
}

static void set_last_error(const qwen3_speech::Status &s) {
    g_last_error = s.message();
}
