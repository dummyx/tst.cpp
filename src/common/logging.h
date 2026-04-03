#ifndef QWEN3_SPEECH_COMMON_LOGGING_H
#define QWEN3_SPEECH_COMMON_LOGGING_H

#include <cstdarg>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>

namespace qwen3_speech {
namespace log {

enum class Level : int {
    DEBUG = 0,
    INFO  = 1,
    WARN  = 2,
    ERROR = 3,
    OFF   = 4,
};

const char *level_string(Level level);

// Callback signature: (level, file, line, message)
using LogCallback = std::function<void(Level, const char *, int, const char *)>;

// Set the global log callback. Pass nullptr to restore the default stderr logger.
void set_callback(LogCallback cb);

// Set the minimum log level. Messages below this level are discarded.
void set_level(Level min_level);

// Get the current minimum log level.
Level get_level();

// Core logging function. Prefer the macros below.
void log_message(Level level, const char *file, int line, const char *fmt, ...);

} // namespace log
} // namespace qwen3_speech

#define QWEN3_LOG_DEBUG(...) \
    ::qwen3_speech::log::log_message(::qwen3_speech::log::Level::DEBUG, __FILE__, __LINE__, __VA_ARGS__)
#define QWEN3_LOG_INFO(...) \
    ::qwen3_speech::log::log_message(::qwen3_speech::log::Level::INFO, __FILE__, __LINE__, __VA_ARGS__)
#define QWEN3_LOG_WARN(...) \
    ::qwen3_speech::log::log_message(::qwen3_speech::log::Level::WARN, __FILE__, __LINE__, __VA_ARGS__)
#define QWEN3_LOG_ERROR(...) \
    ::qwen3_speech::log::log_message(::qwen3_speech::log::Level::ERROR, __FILE__, __LINE__, __VA_ARGS__)

#endif // QWEN3_SPEECH_COMMON_LOGGING_H
