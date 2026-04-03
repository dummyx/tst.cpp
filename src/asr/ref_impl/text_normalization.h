#ifndef QWEN3_SPEECH_ASR_REF_IMPL_TEXT_NORMALIZATION_H
#define QWEN3_SPEECH_ASR_REF_IMPL_TEXT_NORMALIZATION_H

#include <algorithm>
#include <cctype>
#include <string>

namespace qwen3_speech {

inline std::string detect_reference_language(const std::string &asr_text) {
    const std::string prefix = "language ";
    if (asr_text.size() < prefix.size() ||
        asr_text.compare(0, prefix.size(), prefix) != 0) {
        return {};
    }

    size_t pos = prefix.size();
    if (pos >= asr_text.size()) {
        return {};
    }

    const unsigned char first = static_cast<unsigned char>(asr_text[pos]);
    if (!std::isupper(first)) {
        return {};
    }

    ++pos;
    while (pos < asr_text.size()) {
        const unsigned char c = static_cast<unsigned char>(asr_text[pos]);
        if (!std::islower(c)) {
            break;
        }
        ++pos;
    }

    std::string language = asr_text.substr(prefix.size(), pos - prefix.size());
    std::transform(language.begin(), language.end(), language.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return language;
}

inline std::string strip_reference_language_prefix(const std::string &asr_text) {
    const std::string prefix = "language ";
    if (asr_text.size() < prefix.size() ||
        asr_text.compare(0, prefix.size(), prefix) != 0) {
        return asr_text;
    }

    size_t pos = prefix.size();
    if (pos >= asr_text.size()) {
        return {};
    }

    const unsigned char first = static_cast<unsigned char>(asr_text[pos]);
    if (!std::isupper(first)) {
        return asr_text;
    }

    ++pos;
    while (pos < asr_text.size()) {
        const unsigned char c = static_cast<unsigned char>(asr_text[pos]);
        if (!std::islower(c)) {
            break;
        }
        ++pos;
    }

    while (pos < asr_text.size()) {
        const unsigned char c = static_cast<unsigned char>(asr_text[pos]);
        if (c >= 0x80 || !std::isspace(c)) {
            break;
        }
        ++pos;
    }

    return asr_text.substr(pos);
}

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_ASR_REF_IMPL_TEXT_NORMALIZATION_H
