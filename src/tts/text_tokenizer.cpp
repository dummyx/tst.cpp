#include "text_tokenizer.h"
#include "common/logging.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <utility>

namespace qwen3_speech {

// ---------------------------------------------------------------------------
// Regex pre-tokenization pattern (GPT-2 compatible).
//   Splits on:
//     's | 't | 're | 've | 'm | 'll | 'd
//     optional whitespace + non-whitespace + whitespace
//     individual characters
// ---------------------------------------------------------------------------

// Build a byte-to-unicode mapping compatible with GPT-2 BPE.
static std::unordered_map<uint8_t, wchar_t> build_byte_encoder() {
    // These ranges are mapped to themselves; everything else gets shifted.
    //   33-126 (!-~), 161-172 (¡-¬), 174-255 (®-ÿ)
    std::unordered_map<uint8_t, wchar_t> m;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            m[static_cast<uint8_t>(b)] = static_cast<wchar_t>(b);
        } else {
            m[static_cast<uint8_t>(b)] = static_cast<wchar_t>(256 + n);
            ++n;
        }
    }
    return m;
}

static std::unordered_map<wchar_t, uint8_t> build_byte_decoder() {
    auto enc = build_byte_encoder();
    std::unordered_map<wchar_t, uint8_t> dec;
    for (auto &kv : enc) {
        dec[kv.second] = kv.first;
    }
    return dec;
}

static const std::unordered_map<uint8_t, wchar_t> &get_byte_encoder() {
    static auto enc = build_byte_encoder();
    return enc;
}

static const std::unordered_map<wchar_t, uint8_t> &get_byte_decoder() {
    static auto dec = build_byte_decoder();
    return dec;
}

// Convert a UTF-8 byte string to the BPE unicode representation.
static std::wstring utf8_to_bpe_unicode(const std::string &s) {
    auto &enc = get_byte_encoder();
    std::wstring out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out += enc.at(c);
    }
    return out;
}

// Convert BPE unicode back to UTF-8.
static std::string bpe_unicode_to_utf8(const std::wstring &ws) {
    auto &dec = get_byte_decoder();
    std::string out;
    out.reserve(ws.size());
    for (wchar_t wc : ws) {
        auto it = dec.find(wc);
        if (it != dec.end()) {
            out += static_cast<char>(it->second);
        } else {
            // Fallback for characters in the basic range that map to themselves.
            if (wc >= 33 && wc <= 126) {
                out += static_cast<char>(wc);
            } else if (wc >= 161 && wc <= 172) {
                out += static_cast<char>(wc);
            } else if (wc >= 174 && wc <= 255) {
                out += static_cast<char>(wc);
            } else {
                // Wide character — encode as UTF-8.
                if (wc < 0x80) {
                    out += static_cast<char>(wc);
                } else if (wc < 0x800) {
                    out += static_cast<char>(0xC0 | (wc >> 6));
                    out += static_cast<char>(0x80 | (wc & 0x3F));
                } else {
                    out += static_cast<char>(0xE0 | (wc >> 12));
                    out += static_cast<char>(0x80 | ((wc >> 6) & 0x3F));
                    out += static_cast<char>(0x80 | (wc & 0x3F));
                }
            }
        }
    }
    return out;
}

static std::string wchar_to_string(wchar_t wc) {
    return std::string(1, static_cast<char>(wc));
}

// ---------------------------------------------------------------------------
// Hand-coded GPT-2 pre-tokenization (replaces std::regex for performance).
//
// The pattern conceptually matches, in order of priority:
//   's | 't | 're | 've | 'm | 'll | 'd
//   optional-space + letter-run
//   optional-space + digit-run
//   optional-space + punctuation-run
//   whitespace-run
// ---------------------------------------------------------------------------

static bool is_letter(unsigned char c) {
    return std::isalpha(c) || c == '_';
}

static bool is_utf8_continuation(unsigned char c) {
    return (c & 0xC0) == 0x80;
}

/// Advance past a full UTF-8 character starting at \p p.
static const char *skip_utf8_char(const char *p, const char *end) {
    if (p >= end) return p;
    unsigned char c = static_cast<unsigned char>(*p);
    if (c < 0x80) return p + 1;
    int len = (c < 0xE0) ? 2 : (c < 0xF0) ? 3 : 4;
    const char *q = p + 1;
    while (q < end && q < p + len && is_utf8_continuation(static_cast<unsigned char>(*q))) ++q;
    return q;
}

static std::vector<std::string> gpt2_pre_tokenize(const std::string &text) {
    std::vector<std::string> result;
    const char *p = text.data();
    const char *end = p + text.size();

    while (p < end) {
        const char *start = p;
        unsigned char c = static_cast<unsigned char>(*p);

        // 1. Contraction suffixes: 's 't 're 've 'm 'll 'd
        if (c == '\'' && p + 1 < end) {
            unsigned char c1 = static_cast<unsigned char>(p[1]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                result.emplace_back(p, p + 2);
                p += 2;
                continue;
            }
            if (p + 2 < end) {
                unsigned char c2 = static_cast<unsigned char>(p[2]);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    result.emplace_back(p, p + 3);
                    p += 3;
                    continue;
                }
            }
        }

        // 2. Optional space + letter run (including UTF-8 multi-byte letters).
        if (c == ' ' && p + 1 < end && (is_letter(static_cast<unsigned char>(p[1])) ||
            static_cast<unsigned char>(p[1]) >= 0x80)) {
            const char *q = p + 1;
            while (q < end) {
                unsigned char qc = static_cast<unsigned char>(*q);
                if (is_letter(qc) || qc >= 0x80) {
                    q = skip_utf8_char(q, end);
                } else {
                    break;
                }
            }
            result.emplace_back(p, q);
            p = q;
            continue;
        }
        if (is_letter(c) || c >= 0x80) {
            const char *q = p;
            while (q < end) {
                unsigned char qc = static_cast<unsigned char>(*q);
                if (is_letter(qc) || qc >= 0x80) {
                    q = skip_utf8_char(q, end);
                } else {
                    break;
                }
            }
            result.emplace_back(p, q);
            p = q;
            continue;
        }

        // 3. Optional space + digit run.
        if (c == ' ' && p + 1 < end && std::isdigit(static_cast<unsigned char>(p[1]))) {
            const char *q = p + 1;
            while (q < end && std::isdigit(static_cast<unsigned char>(*q))) ++q;
            result.emplace_back(p, q);
            p = q;
            continue;
        }
        if (std::isdigit(c)) {
            const char *q = p;
            while (q < end && std::isdigit(static_cast<unsigned char>(*q))) ++q;
            result.emplace_back(p, q);
            p = q;
            continue;
        }

        // 4. Optional space + punctuation run (non-letter, non-digit, non-space).
        if (c == ' ' && p + 1 < end && !std::isspace(static_cast<unsigned char>(p[1])) &&
            !std::isalnum(static_cast<unsigned char>(p[1])) && p[1] != '_') {
            const char *q = p + 1;
            while (q < end && !std::isspace(static_cast<unsigned char>(*q)) &&
                   !std::isalnum(static_cast<unsigned char>(*q)) &&
                   static_cast<unsigned char>(*q) != '_' &&
                   static_cast<unsigned char>(*q) < 0x80) {
                ++q;
            }
            result.emplace_back(p, q);
            p = q;
            continue;
        }
        if (!std::isspace(c) && !std::isalnum(c) && c != '_' && c < 0x80) {
            const char *q = p;
            while (q < end && !std::isspace(static_cast<unsigned char>(*q)) &&
                   !std::isalnum(static_cast<unsigned char>(*q)) &&
                   static_cast<unsigned char>(*q) != '_' &&
                   static_cast<unsigned char>(*q) < 0x80) {
                ++q;
            }
            result.emplace_back(p, q);
            p = q;
            continue;
        }

        // 5. Whitespace run.
        if (std::isspace(c)) {
            const char *q = p;
            while (q < end && std::isspace(static_cast<unsigned char>(*q))) ++q;
            // If there is non-space text following, keep trailing spaces
            // as their own token (matching the regex \s+(?!\S)|\s+ split).
            result.emplace_back(p, q);
            p = q;
            continue;
        }

        // Fallback: single character.
        p = skip_utf8_char(p, end);
        result.emplace_back(start, p);
    }

    return result;
}

// ---------------------------------------------------------------------------
// Construction / loading
// ---------------------------------------------------------------------------

Qwen3TextTokenizer::Qwen3TextTokenizer(const std::string &model_path)
    : model_path_(model_path) {
    vocab_size_ = 151936;
    bos_token_id_ = 1;
    eos_token_id_ = 2;
    pad_token_id_ = 0;
    im_start_id_  = 151644;
    im_end_id_    = 151645;

    auto st = load_from_directory(model_path);
    if (st.is_ok()) {
        loaded_ = true;
        QWEN3_LOG_INFO("Qwen3TextTokenizer loaded from %s (vocab_size=%d, merges=%zu)",
                       model_path.c_str(), vocab_size_, merges_.size());
    } else {
        QWEN3_LOG_WARN("Qwen3TextTokenizer: could not load from %s: %s. "
                       "Using stub mode.",
                       model_path.c_str(), st.message().c_str());
        loaded_ = false;
    }
}

Status Qwen3TextTokenizer::load_from_directory(const std::string &dir_path) {
    // Try tokenizer.json first (HuggingFace format), then tokenizer.model.
    std::string json_path = dir_path + "/tokenizer.json";
    std::string tiktoken_path = dir_path + "/tokenizer.model";

    // Check for tokenizer.json
    {
        std::ifstream f(json_path);
        if (f.good()) {
            auto st = load_tokenizer_json(json_path);
            if (st.is_ok()) return st;
            QWEN3_LOG_WARN("Failed to parse %s: %s", json_path.c_str(), st.message().c_str());
        }
    }

    // Check for tokenizer.model (tiktoken / sentencepiece)
    {
        std::ifstream f(tiktoken_path);
        if (f.good()) {
            auto st = load_tiktoken_model(tiktoken_path);
            if (st.is_ok()) return st;
            QWEN3_LOG_WARN("Failed to parse %s: %s", tiktoken_path.c_str(), st.message().c_str());
        }
    }

    return Status(QWEN3_SPEECH_STATUS_NOT_FOUND,
                  "no tokenizer.json or tokenizer.model found in " + dir_path);
}

// ── Load tokenizer.json (HuggingFace format) ──────────────────────────────
//
// Minimal parser that extracts:
//   - model.vocab: token → id mapping
//   - model.merges: BPE merge rules
//
Status Qwen3TextTokenizer::load_tokenizer_json(const std::string &path) {
    std::ifstream f(path);
    if (!f.good()) {
        return Status(QWEN3_SPEECH_STATUS_IO_ERROR, "cannot open " + path);
    }

    std::string content((std::istreambuf_iterator<char>(f)),
                         std::istreambuf_iterator<char>());
    f.close();

    // Very simple JSON extraction — find "model" section.
    // We look for the "vocab" object and "merges" array.
    // This is intentionally minimal; a production tokenizer would use a proper JSON parser.

    auto find_section = [](const std::string &json, const std::string &key) -> size_t {
        auto pos = json.find("\"" + key + "\"");
        if (pos == std::string::npos) return std::string::npos;
        pos = json.find(':', pos + key.size() + 2);
        if (pos == std::string::npos) return std::string::npos;
        // skip whitespace
        pos++;
        while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' ||
               json[pos] == '\n' || json[pos] == '\r')) pos++;
        return pos;
    };

    // Extract merges array
    auto merges_pos = find_section(content, "merges");
    if (merges_pos == std::string::npos) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_MODEL,
                      "tokenizer.json: missing 'merges' array");
    }

    // Parse merges
    merges_.clear();
    merge_priority_.clear();
    if (content[merges_pos] == '[') {
        size_t p = merges_pos + 1;
        while (p < content.size()) {
            // Find string
            while (p < content.size() && content[p] != '"') {
                if (content[p] == ']') goto done_merges;
                p++;
            }
            if (p >= content.size()) break;
            p++; // skip opening "
            std::string val;
            while (p < content.size() && content[p] != '"') {
                if (content[p] == '\\' && p + 1 < content.size()) {
                    p++;
                    switch (content[p]) {
                        case 'n': val += '\n'; break;
                        case 't': val += '\t'; break;
                        case '\\': val += '\\'; break;
                        case '"': val += '"'; break;
                        case 'u': {
                            // Skip \uXXXX for now — just store as-is.
                            val += content[p];
                            break;
                        }
                        default: val += content[p]; break;
                    }
                } else {
                    val += content[p];
                }
                p++;
            }
            p++; // skip closing "

            // Split merge rule "left right"
            auto space = val.find(' ');
            if (space != std::string::npos) {
                BpeMerge m;
                m.left  = val.substr(0, space);
                m.right = val.substr(space + 1);
                std::string key = m.left + " " + m.right;
                merge_priority_[key] = static_cast<int32_t>(merges_.size());
                merges_.push_back(std::move(m));
            }

            // Skip to next element
            while (p < content.size() && content[p] != ',' && content[p] != ']') p++;
            if (p < content.size() && content[p] == ',') p++;
        }
    }
done_merges:

    // Extract vocab
    auto vocab_pos = find_section(content, "vocab");
    if (vocab_pos == std::string::npos) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_MODEL,
                      "tokenizer.json: missing 'vocab' object");
    }

    token_to_id_.clear();
    id_to_token_.clear();
    if (content[vocab_pos] == '{') {
        size_t p = vocab_pos + 1;
        while (p < content.size()) {
            // Find key string
            while (p < content.size() && content[p] != '"') {
                if (content[p] == '}') goto done_vocab;
                p++;
            }
            if (p >= content.size()) break;
            p++; // skip opening "
            std::string key;
            while (p < content.size() && content[p] != '"') {
                if (content[p] == '\\' && p + 1 < content.size()) {
                    p++;
                    switch (content[p]) {
                        case 'n': key += '\n'; break;
                        case 't': key += '\t'; break;
                        case '\\': key += '\\'; break;
                        case '"': key += '"'; break;
                        default: key += content[p]; break;
                    }
                } else {
                    key += content[p];
                }
                p++;
            }
            p++; // skip closing "

            // Find colon and value
            while (p < content.size() && content[p] != ':') p++;
            p++; // skip colon
            while (p < content.size() && (content[p] == ' ' || content[p] == '\t')) p++;

            // Parse integer value
            std::string num_str;
            while (p < content.size() && content[p] >= '0' && content[p] <= '9') {
                num_str += content[p];
                p++;
            }
            int32_t id = 0;
            if (!num_str.empty()) {
                try { id = static_cast<int32_t>(std::stoi(num_str)); }
                catch (const std::exception &) { /* malformed id — keep 0 */ }
            }

            token_to_id_[key] = id;
            id_to_token_[id] = key;

            // Skip to next element
            while (p < content.size() && content[p] != ',' && content[p] != '}') p++;
            if (p < content.size() && content[p] == ',') p++;
        }
    }
done_vocab:

    vocab_size_ = static_cast<int32_t>(token_to_id_.size());

    // Look up special token IDs from the vocab.
    auto lookup = [&](const std::string &tok, int32_t &out) {
        auto it = token_to_id_.find(tok);
        if (it != token_to_id_.end()) out = it->second;
    };
    lookup("<|endoftext|>", eos_token_id_);
    lookup("<|endoftext|>", pad_token_id_);
    lookup("<|im_start|>", im_start_id_);
    lookup("<|im_end|>", im_end_id_);

    QWEN3_LOG_INFO("tokenizer.json: loaded %d vocab entries, %zu merge rules",
                   vocab_size_, merges_.size());
    return Status::ok();
}

// ── Load tiktoken model file ───────────────────────────────────────────────
//
// Format: line-based, each line is either:
//   "#version: ..."   — header, ignored
//   "base64_token id" — vocab entry
//   Or a tiktoken BPE file with merge rules.
//
Status Qwen3TextTokenizer::load_tiktoken_model(const std::string &path) {
    std::ifstream f(path);
    if (!f.good()) {
        return Status(QWEN3_SPEECH_STATUS_IO_ERROR, "cannot open " + path);
    }

    token_to_id_.clear();
    id_to_token_.clear();
    merges_.clear();
    merge_priority_.clear();

    std::string line;
    int line_num = 0;
    while (std::getline(f, line)) {
        line_num++;
        if (line.empty() || line[0] == '#') continue;

        // Check if this is a merge rule (space-separated pair) or a vocab entry.
        auto space = line.find(' ');
        if (space == std::string::npos) continue;

        // Try to parse as a merge rule: "left right"
        // Check if the part after the space is not a number.
        std::string right_part = line.substr(space + 1);
        bool is_number = !right_part.empty();
        for (char c : right_part) {
            if (c < '0' || c > '9') { is_number = false; break; }
        }

        if (is_number) {
            // This is a "base64_token id" line
            // For now, store as-is (base64 decode would be needed for full compat).
            int32_t id = 0;
            try { id = static_cast<int32_t>(std::stoi(right_part)); }
            catch (const std::exception &) { continue; }
            std::string token = line.substr(0, space);
            token_to_id_[token] = id;
            id_to_token_[id] = token;
        } else {
            // Merge rule: "left right"
            BpeMerge m;
            m.left  = line.substr(0, space);
            m.right = right_part;
            std::string key = m.left + " " + m.right;
            merge_priority_[key] = static_cast<int32_t>(merges_.size());
            merges_.push_back(std::move(m));
        }
    }

    vocab_size_ = static_cast<int32_t>(token_to_id_.size());
    if (vocab_size_ == 0) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_MODEL,
                      "tokenizer.model: no vocab entries found");
    }

    // Look up special token IDs.
    auto lookup = [&](const std::string &tok, int32_t &out) {
        auto it = token_to_id_.find(tok);
        if (it != token_to_id_.end()) out = it->second;
    };
    lookup("<|endoftext|>", eos_token_id_);
    lookup("<|endoftext|>", pad_token_id_);
    lookup("<|im_start|>", im_start_id_);
    lookup("<|im_end|>", im_end_id_);

    QWEN3_LOG_INFO("tokenizer.model: loaded %d vocab entries, %zu merge rules",
                   vocab_size_, merges_.size());
    return Status::ok();
}

// ---------------------------------------------------------------------------
// Pre-tokenization
// ---------------------------------------------------------------------------

std::vector<std::string> Qwen3TextTokenizer::pre_tokenize(const std::string &text) const {
    return gpt2_pre_tokenize(text);
}

// ---------------------------------------------------------------------------
// BPE algorithm
// ---------------------------------------------------------------------------

std::vector<std::string> Qwen3TextTokenizer::bpe(const std::string &token) const {
    if (merge_priority_.empty()) {
        // No merges loaded — return individual characters.
        std::vector<std::string> chars;
        auto bpe_w = utf8_to_bpe_unicode(token);
        for (wchar_t wc : bpe_w) {
            chars.push_back(wchar_to_string(wc));
        }
        return chars;
    }

    // Convert to BPE unicode representation, then split into individual chars.
    auto bpe_w = utf8_to_bpe_unicode(token);

    // Use a doubly-linked list so merges are O(1) instead of O(n) erase.
    struct Node {
        std::string sym;
        int next = -1;  // index of next node, -1 = end
        int prev = -1;  // index of prev node, -1 = start
        bool alive = true;
    };
    const int n = static_cast<int>(bpe_w.size());
    if (n <= 1) {
        std::vector<std::string> out;
        for (wchar_t wc : bpe_w) out.push_back(wchar_to_string(wc));
        return out;
    }

    std::vector<Node> nodes(n);
    for (int i = 0; i < n; ++i) {
        nodes[i].sym = wchar_to_string(bpe_w[i]);
        nodes[i].prev = i - 1;
        nodes[i].next = (i + 1 < n) ? i + 1 : -1;
    }

    // Helper: look up merge priority for the pair at (idx, nodes[idx].next).
    auto pair_priority = [&](int idx) -> int32_t {
        if (idx < 0 || !nodes[idx].alive) return INT32_MAX;
        int nxt = nodes[idx].next;
        if (nxt < 0) return INT32_MAX;
        std::string key = nodes[idx].sym + " " + nodes[nxt].sym;
        auto it = merge_priority_.find(key);
        return it != merge_priority_.end() ? it->second : INT32_MAX;
    };

    // Iteratively merge the globally best pair.
    // Each iteration we find the best pair in a linear scan, then merge it and
    // only need to recheck the two neighbouring pairs.  Total work is O(n * m)
    // where m is the number of merges applied (typically small).
    int alive_count = n;
    while (alive_count > 1) {
        int32_t best_prio = INT32_MAX;
        int best_idx = -1;
        for (int i = 0; i < n; ++i) {
            if (!nodes[i].alive) continue;
            int32_t p = pair_priority(i);
            if (p < best_prio) {
                best_prio = p;
                best_idx = i;
            }
        }
        if (best_prio == INT32_MAX) break;

        // Merge best_idx with its next node.
        int nxt = nodes[best_idx].next;
        nodes[best_idx].sym += nodes[nxt].sym;
        nodes[nxt].alive = false;
        nodes[best_idx].next = nodes[nxt].next;
        if (nodes[nxt].next >= 0) {
            nodes[nodes[nxt].next].prev = best_idx;
        }
        --alive_count;
    }

    // Collect surviving symbols in order.
    std::vector<std::string> out;
    out.reserve(static_cast<size_t>(alive_count));
    for (int i = 0; i < n; ++i) {
        if (nodes[i].alive) out.push_back(std::move(nodes[i].sym));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Encode
// ---------------------------------------------------------------------------

Result<std::vector<int32_t>> Qwen3TextTokenizer::encode(
    const std::string &text, const std::string &language) {
    (void)language;

    if (text.empty()) {
        return std::vector<int32_t>{};
    }

    if (token_to_id_.empty()) {
        return Status(QWEN3_SPEECH_STATUS_NOT_SUPPORTED,
                      "tokenizer not loaded; no vocabulary available");
    }

    std::vector<int32_t> ids;

    // Check if the entire text is a special token.
    auto special_it = token_to_id_.find(text);
    if (special_it != token_to_id_.end()) {
        ids.push_back(special_it->second);
        return ids;
    }

    // Pre-tokenize into words, then BPE each word.
    auto words = pre_tokenize(text);
    for (auto &word : words) {
        auto tokens = bpe(word);
        for (auto &tok : tokens) {
            auto it = token_to_id_.find(tok);
            if (it != token_to_id_.end()) {
                ids.push_back(it->second);
            } else {
                // Unknown token: try individual bytes.
                for (unsigned char c : tok) {
                    auto &enc = get_byte_encoder();
                    wchar_t wc = enc.at(c);
                    std::wstring ws(1, wc);
                    std::string s(ws.begin(), ws.end());
                    auto bit = token_to_id_.find(s);
                    if (bit != token_to_id_.end()) {
                        ids.push_back(bit->second);
                    }
                    // If still not found, skip — we can't encode this byte.
                }
            }
        }
    }

    return ids;
}

// ---------------------------------------------------------------------------
// Decode
// ---------------------------------------------------------------------------

Result<std::string> Qwen3TextTokenizer::decode(const int32_t *tokens,
                                                size_t count) {
    if (!tokens || count == 0) {
        return std::string{};
    }

    if (id_to_token_.empty()) {
        return Status(QWEN3_SPEECH_STATUS_NOT_SUPPORTED,
                      "tokenizer not loaded; no vocabulary available");
    }

    std::wstring accumulated;
    for (size_t i = 0; i < count; ++i) {
        auto it = id_to_token_.find(tokens[i]);
        if (it == id_to_token_.end()) continue;
        const std::string &tok = it->second;

        // Check for special tokens — skip them in decoded output.
        if (tok.size() > 1 && tok[0] == '<' && tok.back() == '>') {
            // Special token — could represent whitespace or formatting.
            if (tok == "<|endoftext|>") continue;
            if (tok.find("<|im_") == 0) continue;
            if (tok.find("<|") == 0) continue;
        }

        // The token is in BPE unicode space — convert back.
        std::wstring ws(tok.begin(), tok.end());
        accumulated += ws;
    }

    return bpe_unicode_to_utf8(accumulated);
}

// ---------------------------------------------------------------------------
// Chat template encoding
// ---------------------------------------------------------------------------

Result<std::vector<int32_t>> Qwen3TextTokenizer::encode_chat_prompt(
    const std::string &text,
    const std::string &language,
    const std::string &instruction) {
    (void)language;
    (void)instruction;

    // Build the Qwen3 chat-format prompt:
    //   <|im_start|>system\nYou are a speech assistant.<|im_end|>\n
    //   <|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n
    //
    // We encode each piece separately and concatenate.

    std::vector<int32_t> ids;

    auto add_special = [&](int32_t id) { ids.push_back(id); };
    auto add_text = [&](const std::string &t) {
        auto r = encode(t);
        if (r.is_ok()) {
            auto &v = r.value();
            ids.insert(ids.end(), v.begin(), v.end());
        }
    };

    // System message
    add_special(im_start_id_);
    add_text("system\nYou are a speech assistant.");
    add_special(im_end_id_);
    add_text("\n");

    // User message
    add_special(im_start_id_);
    add_text("user\n");
    add_text(text);
    add_special(im_end_id_);
    add_text("\n");

    // Assistant prefix
    add_special(im_start_id_);
    add_text("assistant\n");

    return ids;
}

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------

int32_t Qwen3TextTokenizer::vocab_size() const { return vocab_size_; }
int32_t Qwen3TextTokenizer::bos_token() const { return bos_token_id_; }
int32_t Qwen3TextTokenizer::eos_token() const { return eos_token_id_; }
int32_t Qwen3TextTokenizer::pad_token() const { return pad_token_id_; }

} // namespace qwen3_speech
