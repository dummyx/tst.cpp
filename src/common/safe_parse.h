#ifndef QWEN3_SPEECH_COMMON_SAFE_PARSE_H
#define QWEN3_SPEECH_COMMON_SAFE_PARSE_H

#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwen3_speech {

/// Parse a string as int32_t, returning \p fallback on failure.
inline int32_t safe_stoi(const std::string &s, int32_t fallback = 0) {
    try {
        return static_cast<int32_t>(std::stoi(s));
    } catch (const std::exception &) {
        return fallback;
    }
}

/// Parse a string as int32_t, clamped to [lo, hi], returning \p fallback on failure.
inline int32_t safe_stoi_range(const std::string &s, int32_t lo, int32_t hi,
                               int32_t fallback = 0) {
    int32_t v = safe_stoi(s, fallback);
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_COMMON_SAFE_PARSE_H
