#include "qwen3_speech/model_manifest.h"
#include "logging.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <vector>

namespace qwen3_speech {

namespace {

// ---------------------------------------------------------------------------
// Minimal JSON parser -- handles the subset used by ModelManifest:
//   - objects with string keys
//   - string, integer, array-of-objects, and flat object values
//   - no unicode escapes beyond \uXXXX passthrough, no nested arrays
// ---------------------------------------------------------------------------

enum class JsonToken {
    LBRACE, RBRACE, LBRACKET, RBRACKET, COLON, COMMA,
    STRING, NUMBER, TRUE_VAL, FALSE_VAL, NULL_VAL, END, ERROR
};

struct JsonLexer {
    const char *p;
    const char *end;
    std::string str_value;
    int64_t num_value = 0;

    explicit JsonLexer(const std::string &src)
        : p(src.data()), end(src.data() + src.size()) {}

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    JsonToken next() {
        skip_ws();
        if (p >= end) return JsonToken::END;

        char c = *p++;
        switch (c) {
        case '{': return JsonToken::LBRACE;
        case '}': return JsonToken::RBRACE;
        case '[': return JsonToken::LBRACKET;
        case ']': return JsonToken::RBRACKET;
        case ':': return JsonToken::COLON;
        case ',': return JsonToken::COMMA;
        case '"': return read_string();
        case 't':
            if (p + 3 <= end && std::memcmp(p, "rue", 3) == 0) { p += 3; return JsonToken::TRUE_VAL; }
            return JsonToken::ERROR;
        case 'f':
            if (p + 4 <= end && std::memcmp(p, "alse", 4) == 0) { p += 4; return JsonToken::FALSE_VAL; }
            return JsonToken::ERROR;
        case 'n':
            if (p + 3 <= end && std::memcmp(p, "ull", 3) == 0) { p += 3; return JsonToken::NULL_VAL; }
            return JsonToken::ERROR;
        default:
            if (c == '-' || (c >= '0' && c <= '9')) {
                return read_number(c);
            }
            return JsonToken::ERROR;
        }
    }

    JsonToken read_string() {
        str_value.clear();
        while (p < end) {
            char c = *p++;
            if (c == '"') return JsonToken::STRING;
            if (c == '\\') {
                if (p >= end) return JsonToken::ERROR;
                char esc = *p++;
                switch (esc) {
                case '"':  str_value += '"'; break;
                case '\\': str_value += '\\'; break;
                case '/':  str_value += '/'; break;
                case 'b':  str_value += '\b'; break;
                case 'f':  str_value += '\f'; break;
                case 'n':  str_value += '\n'; break;
                case 'r':  str_value += '\r'; break;
                case 't':  str_value += '\t'; break;
                case 'u':
                    // Pass through \\uXXXX as literal characters (good enough for identifiers).
                    str_value += "\\u";
                    for (int i = 0; i < 4 && p < end; ++i) {
                        str_value += *p++;
                    }
                    break;
                default: return JsonToken::ERROR;
                }
            } else {
                str_value += c;
            }
        }
        return JsonToken::ERROR; // unterminated string
    }

    JsonToken read_number(char first) {
        std::string buf;
        buf += first;
        while (p < end && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' || *p == 'E' || *p == '+' || *p == '-')) {
            buf += *p++;
        }
        // Parse as integer (sufficient for manifest fields).
        num_value = 0;
        bool negative = false;
        size_t idx = 0;
        if (buf[0] == '-') { negative = true; idx = 1; }
        for (; idx < buf.size(); ++idx) {
            char ch = buf[idx];
            if (ch == '.' || ch == 'e' || ch == 'E') break; // ignore fractional part
            if (ch < '0' || ch > '9') break;
            num_value = num_value * 10 + (ch - '0');
        }
        if (negative) num_value = -num_value;
        str_value = buf; // keep original for string retrieval
        return JsonToken::NUMBER;
    }

    // Peek at the next non-whitespace character without consuming.
    char peek() {
        skip_ws();
        return (p < end) ? *p : '\0';
    }
};

// Skip an arbitrary JSON value (for fields we don't care about).
bool json_skip_value(JsonLexer &lex) {
    JsonToken tok = lex.next();
    switch (tok) {
    case JsonToken::STRING:
    case JsonToken::NUMBER:
    case JsonToken::TRUE_VAL:
    case JsonToken::FALSE_VAL:
    case JsonToken::NULL_VAL:
        return true;
    case JsonToken::LBRACE: {
        // Skip object
        if (lex.peek() == '}') { lex.next(); return true; }
        while (true) {
            if (lex.next() != JsonToken::STRING) return false; // key
            if (lex.next() != JsonToken::COLON) return false;
            if (!json_skip_value(lex)) return false;
            JsonToken t = lex.next();
            if (t == JsonToken::RBRACE) return true;
            if (t != JsonToken::COMMA) return false;
        }
    }
    case JsonToken::LBRACKET: {
        if (lex.peek() == ']') { lex.next(); return true; }
        while (true) {
            if (!json_skip_value(lex)) return false;
            JsonToken t = lex.next();
            if (t == JsonToken::RBRACKET) return true;
            if (t != JsonToken::COMMA) return false;
        }
    }
    default:
        return false;
    }
}

qwen3_speech_model_type_t parse_model_type(const std::string &s) {
    if (s == "tts")             return QWEN3_SPEECH_MODEL_TTS;
    if (s == "asr")             return QWEN3_SPEECH_MODEL_ASR;
    if (s == "aligner")         return QWEN3_SPEECH_MODEL_ALIGNER;
    if (s == "audio_tokenizer") return QWEN3_SPEECH_MODEL_AUDIO_TOKENIZER;
    return QWEN3_SPEECH_MODEL_TTS;
}

const char *model_type_string(qwen3_speech_model_type_t t) {
    switch (t) {
    case QWEN3_SPEECH_MODEL_TTS:             return "tts";
    case QWEN3_SPEECH_MODEL_ASR:             return "asr";
    case QWEN3_SPEECH_MODEL_ALIGNER:         return "aligner";
    case QWEN3_SPEECH_MODEL_AUDIO_TOKENIZER: return "audio_tokenizer";
    default:                                 return "unknown";
    }
}

qwen3_speech_precision_t parse_precision(const std::string &s) {
    if (s == "f32")  return QWEN3_SPEECH_PRECISION_F32;
    if (s == "f16")  return QWEN3_SPEECH_PRECISION_F16;
    if (s == "q8_0") return QWEN3_SPEECH_PRECISION_Q8_0;
    if (s == "q4_0") return QWEN3_SPEECH_PRECISION_Q4_0;
    if (s == "q4_1") return QWEN3_SPEECH_PRECISION_Q4_1;
    return QWEN3_SPEECH_PRECISION_F16;
}

const char *precision_string(qwen3_speech_precision_t p) {
    switch (p) {
    case QWEN3_SPEECH_PRECISION_F32:  return "f32";
    case QWEN3_SPEECH_PRECISION_F16:  return "f16";
    case QWEN3_SPEECH_PRECISION_Q8_0: return "q8_0";
    case QWEN3_SPEECH_PRECISION_Q4_0: return "q4_0";
    case QWEN3_SPEECH_PRECISION_Q4_1: return "q4_1";
    default:                          return "unknown";
    }
}

struct CapName {
    const char *name;
    qwen3_speech_model_caps_t bit;
};

static const CapName cap_names[] = {
    {"voice_clone",              QWEN3_SPEECH_CAP_VOICE_CLONE},
    {"speaker_embedding_extract", QWEN3_SPEECH_CAP_SPEAKER_EMBED_EXTRACT},
    {"speaker_embedding_reuse",  QWEN3_SPEECH_CAP_SPEAKER_EMBED_REUSE},
    {"voice_design",             QWEN3_SPEECH_CAP_VOICE_DESIGN},
    {"custom_voice",             QWEN3_SPEECH_CAP_CUSTOM_VOICE},
    {"instruction_control",      QWEN3_SPEECH_CAP_INSTRUCTION_CONTROL},
    {"streaming_tts",            QWEN3_SPEECH_CAP_STREAMING_TTS},
    {"audio_tokenizer_encode",   QWEN3_SPEECH_CAP_AUDIO_TOKENIZER_ENCODE},
    {"audio_tokenizer_decode",   QWEN3_SPEECH_CAP_AUDIO_TOKENIZER_DECODE},
    {"language_detection",       QWEN3_SPEECH_CAP_LANGUAGE_DETECTION},
    {"timestamps",               QWEN3_SPEECH_CAP_TIMESTAMPS},
    {"forced_alignment",         QWEN3_SPEECH_CAP_FORCED_ALIGNMENT},
    {"streaming_asr",            QWEN3_SPEECH_CAP_STREAMING_ASR},
    {"batch_inference",          QWEN3_SPEECH_CAP_BATCH_INFERENCE},
};

qwen3_speech_model_caps_t parse_capability(const std::string &name) {
    for (const auto &cn : cap_names) {
        if (name == cn.name) return cn.bit;
    }
    return 0;
}

// Parse an artifact object: {"logical_name":"...", "filename":"...", ...}
bool parse_artifact(JsonLexer &lex, ModelArtifact &art) {
    // Expects opening brace already consumed.
    if (lex.peek() == '}') { lex.next(); return true; }
    while (true) {
        if (lex.next() != JsonToken::STRING) return false;
        std::string key = lex.str_value;
        if (lex.next() != JsonToken::COLON) return false;
        if (lex.next() != JsonToken::STRING) return false;
        std::string val = lex.str_value;

        if (key == "logical_name")  art.logical_name = val;
        else if (key == "filename") art.filename = val;
        else if (key == "format")   art.format = val;
        else if (key == "backend_hint") art.backend_hint = val;

        JsonToken t = lex.next();
        if (t == JsonToken::RBRACE) return true;
        if (t != JsonToken::COMMA) return false;
    }
}

// Escape a string for JSON output.
std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (char c : s) {
        switch (c) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:   out += c; break;
        }
    }
    return out;
}

} // anonymous namespace

Result<ModelManifest> ModelManifest::load_from_json(const std::string &json) {
    ModelManifest m;
    JsonLexer lex(json);

    if (lex.next() != JsonToken::LBRACE) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "manifest JSON must be an object");
    }

    if (lex.peek() == '}') { lex.next(); return m; }

    while (true) {
        JsonToken key_tok = lex.next();
        if (key_tok != JsonToken::STRING) {
            return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "expected string key in manifest");
        }
        std::string key = lex.str_value;

        if (lex.next() != JsonToken::COLON) {
            return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "expected ':' after key");
        }

        if (key == "model_id") {
            if (lex.next() != JsonToken::STRING) return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "model_id must be a string");
            m.model_id = lex.str_value;
        } else if (key == "model_type") {
            if (lex.next() != JsonToken::STRING) return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "model_type must be a string");
            m.model_type = parse_model_type(lex.str_value);
        } else if (key == "variant") {
            if (lex.next() != JsonToken::STRING) return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "variant must be a string");
            m.variant = lex.str_value;
        } else if (key == "precision") {
            if (lex.next() != JsonToken::STRING) return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "precision must be a string");
            m.precision = parse_precision(lex.str_value);
        } else if (key == "sample_rate") {
            if (lex.next() != JsonToken::NUMBER) return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "sample_rate must be a number");
            m.sample_rate = static_cast<int32_t>(lex.num_value);
        } else if (key == "tensor_naming_version") {
            if (lex.next() != JsonToken::NUMBER) return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "tensor_naming_version must be a number");
            m.tensor_naming_version = static_cast<uint32_t>(lex.num_value);
        } else if (key == "conversion_tool") {
            if (lex.next() != JsonToken::STRING) return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "conversion_tool must be a string");
            m.conversion_tool = lex.str_value;
        } else if (key == "conversion_commit") {
            if (lex.next() != JsonToken::STRING) return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "conversion_commit must be a string");
            m.conversion_commit = lex.str_value;
        } else if (key == "capabilities") {
            // Array of capability strings.
            if (lex.next() != JsonToken::LBRACKET) {
                return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "capabilities must be an array");
            }
            m.capabilities = 0;
            if (lex.peek() != ']') {
                while (true) {
                    if (lex.next() != JsonToken::STRING) {
                        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "capability must be a string");
                    }
                    m.capabilities |= parse_capability(lex.str_value);
                    JsonToken t = lex.next();
                    if (t == JsonToken::RBRACKET) break;
                    if (t != JsonToken::COMMA) {
                        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "expected ',' or ']' in capabilities array");
                    }
                }
            } else {
                lex.next(); // consume ']'
            }
        } else if (key == "artifacts") {
            if (lex.next() != JsonToken::LBRACKET) {
                return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "artifacts must be an array");
            }
            if (lex.peek() != ']') {
                while (true) {
                    if (lex.next() != JsonToken::LBRACE) {
                        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "artifact must be an object");
                    }
                    ModelArtifact art;
                    if (!parse_artifact(lex, art)) {
                        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "failed to parse artifact");
                    }
                    m.artifacts.push_back(std::move(art));
                    JsonToken t = lex.next();
                    if (t == JsonToken::RBRACKET) break;
                    if (t != JsonToken::COMMA) {
                        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "expected ',' or ']' in artifacts array");
                    }
                }
            } else {
                lex.next(); // consume ']'
            }
        } else if (key == "metadata") {
            if (lex.next() != JsonToken::LBRACE) {
                return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "metadata must be an object");
            }
            if (lex.peek() != '}') {
                while (true) {
                    if (lex.next() != JsonToken::STRING) {
                        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "metadata key must be a string");
                    }
                    std::string mk = lex.str_value;
                    if (lex.next() != JsonToken::COLON) {
                        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "expected ':' in metadata");
                    }
                    JsonToken vt = lex.next();
                    if (vt == JsonToken::STRING) {
                        m.metadata[mk] = lex.str_value;
                    } else if (vt == JsonToken::NUMBER) {
                        m.metadata[mk] = lex.str_value; // store number as string
                    } else if (vt == JsonToken::TRUE_VAL) {
                        m.metadata[mk] = "true";
                    } else if (vt == JsonToken::FALSE_VAL) {
                        m.metadata[mk] = "false";
                    } else {
                        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "unsupported metadata value type");
                    }
                    JsonToken t = lex.next();
                    if (t == JsonToken::RBRACE) break;
                    if (t != JsonToken::COMMA) {
                        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "expected ',' or '}' in metadata");
                    }
                }
            } else {
                lex.next(); // consume '}'
            }
        } else {
            // Unknown field -- skip it.
            if (!json_skip_value(lex)) {
                return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                              "failed to skip unknown field: " + key);
            }
        }

        JsonToken sep = lex.next();
        if (sep == JsonToken::RBRACE) break;
        if (sep != JsonToken::COMMA) {
            return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "expected ',' or '}' in manifest object");
        }
    }

    return m;
}

Result<ModelManifest> ModelManifest::load_from_file(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) {
        return Status(QWEN3_SPEECH_STATUS_IO_ERROR, "cannot open manifest file: " + path);
    }

    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);

    if (size <= 0 || size > (1 << 24)) { // 16 MB sanity limit
        fclose(f);
        return Status(QWEN3_SPEECH_STATUS_IO_ERROR, "manifest file empty or too large: " + path);
    }

    std::string json(static_cast<size_t>(size), '\0');
    size_t read_count = fread(&json[0], 1, json.size(), f);
    fclose(f);

    if (read_count != json.size()) {
        return Status(QWEN3_SPEECH_STATUS_IO_ERROR, "failed to read manifest file: " + path);
    }

    return load_from_json(json);
}

Status ModelManifest::save_to_file(const std::string &path) const {
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) {
        return Status(QWEN3_SPEECH_STATUS_IO_ERROR, "cannot open file for writing: " + path);
    }

    std::ostringstream os;
    os << "{\n";
    os << "  \"model_id\": \"" << json_escape(model_id) << "\",\n";
    os << "  \"model_type\": \"" << model_type_string(model_type) << "\",\n";
    os << "  \"variant\": \"" << json_escape(variant) << "\",\n";
    os << "  \"precision\": \"" << precision_string(precision) << "\",\n";
    os << "  \"sample_rate\": " << sample_rate << ",\n";
    os << "  \"tensor_naming_version\": " << tensor_naming_version << ",\n";
    os << "  \"conversion_tool\": \"" << json_escape(conversion_tool) << "\",\n";
    os << "  \"conversion_commit\": \"" << json_escape(conversion_commit) << "\",\n";

    // Capabilities
    os << "  \"capabilities\": [";
    bool first = true;
    for (const auto &cn : cap_names) {
        if (capabilities & cn.bit) {
            if (!first) os << ", ";
            os << "\"" << cn.name << "\"";
            first = false;
        }
    }
    os << "],\n";

    // Artifacts
    os << "  \"artifacts\": [\n";
    for (size_t i = 0; i < artifacts.size(); ++i) {
        const auto &a = artifacts[i];
        os << "    {\n";
        os << "      \"logical_name\": \"" << json_escape(a.logical_name) << "\",\n";
        os << "      \"filename\": \"" << json_escape(a.filename) << "\",\n";
        os << "      \"format\": \"" << json_escape(a.format) << "\",\n";
        os << "      \"backend_hint\": \"" << json_escape(a.backend_hint) << "\"\n";
        os << "    }";
        if (i + 1 < artifacts.size()) os << ",";
        os << "\n";
    }
    os << "  ],\n";

    // Metadata
    os << "  \"metadata\": {";
    first = true;
    for (const auto &kv : metadata) {
        if (!first) os << ",";
        os << "\n    \"" << json_escape(kv.first) << "\": \"" << json_escape(kv.second) << "\"";
        first = false;
    }
    if (!metadata.empty()) os << "\n  ";
    os << "}\n";

    os << "}\n";

    std::string out = os.str();
    size_t written = fwrite(out.data(), 1, out.size(), f);
    fclose(f);

    if (written != out.size()) {
        return Status(QWEN3_SPEECH_STATUS_IO_ERROR, "failed to write manifest file: " + path);
    }

    return Status::ok();
}

} // namespace qwen3_speech
