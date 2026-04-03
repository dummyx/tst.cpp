#ifndef QWEN3_SPEECH_ASR_REF_IMPL_STREAM_TEXT_ASSEMBLY_H
#define QWEN3_SPEECH_ASR_REF_IMPL_STREAM_TEXT_ASSEMBLY_H

#include <sstream>
#include <string>
#include <vector>

namespace qwen3_speech {

inline std::vector<std::string> split_words(const std::string &text) {
    std::vector<std::string> words;
    std::istringstream stream(text);
    std::string word;
    while (stream >> word) {
        words.push_back(word);
    }
    return words;
}

inline std::string join_words(const std::vector<std::string> &words) {
    std::string joined;
    for (size_t i = 0; i < words.size(); ++i) {
        if (i > 0) {
            joined.push_back(' ');
        }
        joined += words[i];
    }
    return joined;
}

inline std::string common_prefix_text(const std::string &lhs,
                                      const std::string &rhs) {
    const auto lhs_words = split_words(lhs);
    const auto rhs_words = split_words(rhs);
    const size_t limit = std::min(lhs_words.size(), rhs_words.size());

    std::vector<std::string> prefix;
    prefix.reserve(limit);
    for (size_t i = 0; i < limit; ++i) {
        if (lhs_words[i] != rhs_words[i]) {
            break;
        }
        prefix.push_back(lhs_words[i]);
    }
    return join_words(prefix);
}

inline std::string merge_text_with_overlap(const std::string &prefix,
                                           const std::string &suffix) {
    if (prefix.empty()) {
        return suffix;
    }
    if (suffix.empty()) {
        return prefix;
    }

    const auto prefix_words = split_words(prefix);
    const auto suffix_words = split_words(suffix);
    const size_t max_overlap = std::min(prefix_words.size(), suffix_words.size());

    size_t overlap = 0;
    for (size_t candidate = max_overlap; candidate > 0; --candidate) {
        bool matches = true;
        for (size_t i = 0; i < candidate; ++i) {
            if (prefix_words[prefix_words.size() - candidate + i] != suffix_words[i]) {
                matches = false;
                break;
            }
        }
        if (matches) {
            overlap = candidate;
            break;
        }
    }

    std::vector<std::string> merged = prefix_words;
    merged.insert(merged.end(),
                  suffix_words.begin() + static_cast<std::ptrdiff_t>(overlap),
                  suffix_words.end());
    return join_words(merged);
}

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_ASR_REF_IMPL_STREAM_TEXT_ASSEMBLY_H
