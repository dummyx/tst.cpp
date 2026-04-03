#include "logging.h"

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <mutex>

namespace qwen3_speech {
namespace log {

static std::mutex g_log_mutex;
static LogCallback g_callback;
static std::atomic<Level> g_min_level{Level::INFO};

const char *level_string(Level level) {
    switch (level) {
    case Level::DEBUG: return "DEBUG";
    case Level::INFO:  return "INFO";
    case Level::WARN:  return "WARN";
    case Level::ERROR: return "ERROR";
    case Level::OFF:   return "OFF";
    default:           return "?";
    }
}

static void default_stderr_logger(Level level, const char *file, int line,
                                   const char *message) {
    fprintf(stderr, "[%s] %s:%d: %s\n", level_string(level), file, line, message);
}

void set_callback(LogCallback cb) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    g_callback = std::move(cb);
}

void set_level(Level min_level) {
    g_min_level.store(min_level, std::memory_order_relaxed);
}

Level get_level() {
    return g_min_level.load(std::memory_order_relaxed);
}

void log_message(Level level, const char *file, int line, const char *fmt, ...) {
    if (static_cast<int>(level) < static_cast<int>(g_min_level.load(std::memory_order_relaxed))) {
        return;
    }

    char buf[2048];
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);

    // Fast path: when no user callback is registered, write to stderr without
    // taking the mutex.  fprintf is already thread-safe on POSIX and Windows,
    // so this avoids serialising all threads through a single lock.
    {
        std::lock_guard<std::mutex> lock(g_log_mutex);
        if (g_callback) {
            g_callback(level, file, line, buf);
            return;
        }
    }
    default_stderr_logger(level, file, line, buf);
}

} // namespace log
} // namespace qwen3_speech
