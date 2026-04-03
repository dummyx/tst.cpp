#include "audio_format.h"
#include "logging.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace qwen3_speech {

namespace {

#pragma pack(push, 1)
struct WavHeader {
    char riff_tag[4];        // "RIFF"
    uint32_t file_size;      // file size - 8
    char wave_tag[4];        // "WAVE"
};

struct WavChunkHeader {
    char id[4];
    uint32_t size;
};

struct WavFmtChunk {
    uint16_t audio_format;   // 1 = PCM, 3 = IEEE float
    uint16_t num_channels;
    uint32_t sample_rate;
    uint32_t byte_rate;
    uint16_t block_align;
    uint16_t bits_per_sample;
};
#pragma pack(pop)

bool tag_eq(const char *a, const char *b) {
    return std::memcmp(a, b, 4) == 0;
}

void write_tag(char *dst, const char *src) {
    std::memcpy(dst, src, 4);
}

// Clamp a float to [-1, 1] and convert to int16.
int16_t float_to_int16(float v) {
    v = std::max(-1.0f, std::min(1.0f, v));
    return static_cast<int16_t>(v * 32767.0f);
}

float int16_to_float(int16_t v) {
    return static_cast<float>(v) / 32768.0f;
}

} // anonymous namespace

Result<AudioBuffer> wav_read_memory(const uint8_t *data, size_t size) {
    if (size < sizeof(WavHeader)) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "data too small for WAV header");
    }

    WavHeader header;
    std::memcpy(&header, data, sizeof(header));
    if (!tag_eq(header.riff_tag, "RIFF") || !tag_eq(header.wave_tag, "WAVE")) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "not a valid WAV file");
    }

    size_t pos = sizeof(WavHeader);
    WavFmtChunk fmt{};
    bool found_fmt = false;
    const uint8_t *pcm_data = nullptr;
    uint32_t pcm_size = 0;

    while (pos + sizeof(WavChunkHeader) <= size) {
        WavChunkHeader chunk;
        std::memcpy(&chunk, data + pos, sizeof(chunk));
        pos += sizeof(WavChunkHeader);

        if (tag_eq(chunk.id, "fmt ")) {
            if (chunk.size < sizeof(WavFmtChunk)) {
                return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "fmt chunk too small");
            }
            std::memcpy(&fmt, data + pos, sizeof(WavFmtChunk));
            found_fmt = true;
        } else if (tag_eq(chunk.id, "data")) {
            pcm_data = data + pos;
            pcm_size = chunk.size;
            if (pos + pcm_size > size) {
                pcm_size = static_cast<uint32_t>(size - pos);
            }
            // Once we have fmt and data, we can stop.
            if (found_fmt) break;
        }

        // Advance to next chunk (chunks are 2-byte aligned).
        uint32_t advance = chunk.size + (chunk.size & 1);
        pos += advance;
    }

    if (!found_fmt) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "WAV file missing fmt chunk");
    }
    if (pcm_data == nullptr || pcm_size == 0) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "WAV file missing data chunk");
    }

    bool is_pcm_int = (fmt.audio_format == 1);
    bool is_pcm_float = (fmt.audio_format == 3);

    if (!is_pcm_int && !is_pcm_float) {
        return Status(QWEN3_SPEECH_STATUS_NOT_SUPPORTED,
                      "unsupported WAV format (only PCM int16 and float32 supported)");
    }

    if (is_pcm_int && fmt.bits_per_sample != 16) {
        return Status(QWEN3_SPEECH_STATUS_NOT_SUPPORTED,
                      "only 16-bit integer PCM WAV is supported");
    }
    if (is_pcm_float && fmt.bits_per_sample != 32) {
        return Status(QWEN3_SPEECH_STATUS_NOT_SUPPORTED,
                      "only 32-bit float PCM WAV is supported");
    }

    uint32_t bytes_per_sample = fmt.bits_per_sample / 8;
    uint32_t frame_size = bytes_per_sample * fmt.num_channels;
    if (frame_size == 0) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "invalid frame size");
    }
    uint32_t num_frames = pcm_size / frame_size;

    std::vector<float> samples(static_cast<size_t>(num_frames) * fmt.num_channels);

    if (is_pcm_int) {
        const int16_t *src = reinterpret_cast<const int16_t *>(pcm_data);
        for (size_t i = 0; i < samples.size(); ++i) {
            samples[i] = int16_to_float(src[i]);
        }
    } else {
        const float *src = reinterpret_cast<const float *>(pcm_data);
        std::memcpy(samples.data(), src, samples.size() * sizeof(float));
    }

    return AudioBuffer(std::move(samples),
                       static_cast<int32_t>(fmt.sample_rate),
                       static_cast<int32_t>(fmt.num_channels));
}

Result<AudioBuffer> wav_read(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) {
        return Status(QWEN3_SPEECH_STATUS_IO_ERROR,
                      "cannot open file: " + path);
    }

    fseek(f, 0, SEEK_END);
    long file_size = ftell(f);
    fseek(f, 0, SEEK_SET);

    if (file_size <= 0) {
        fclose(f);
        return Status(QWEN3_SPEECH_STATUS_IO_ERROR, "empty or unreadable file: " + path);
    }

    std::vector<uint8_t> buf(static_cast<size_t>(file_size));
    size_t read_count = fread(buf.data(), 1, buf.size(), f);
    fclose(f);

    if (read_count != buf.size()) {
        return Status(QWEN3_SPEECH_STATUS_IO_ERROR, "failed to read entire file: " + path);
    }

    return wav_read_memory(buf.data(), buf.size());
}

static Status wav_write_impl(const std::string &path, const AudioBuffer &buffer,
                              bool as_float) {
    if (buffer.empty()) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "cannot write empty audio buffer");
    }

    FILE *f = fopen(path.c_str(), "wb");
    if (!f) {
        return Status(QWEN3_SPEECH_STATUS_IO_ERROR, "cannot open file for writing: " + path);
    }

    uint16_t bits = as_float ? 32 : 16;
    uint16_t audio_format = as_float ? 3 : 1;
    uint32_t bytes_per_sample = bits / 8;
    uint32_t num_channels = static_cast<uint32_t>(buffer.channels());
    uint32_t sample_rate = static_cast<uint32_t>(buffer.sample_rate());
    uint32_t num_samples = static_cast<uint32_t>(buffer.sample_count());
    uint32_t data_size = num_samples * bytes_per_sample;

    WavHeader header;
    write_tag(header.riff_tag, "RIFF");
    header.file_size = 4 + (8 + 16) + (8 + data_size);
    write_tag(header.wave_tag, "WAVE");

    WavChunkHeader fmt_chunk_header;
    write_tag(fmt_chunk_header.id, "fmt ");
    fmt_chunk_header.size = 16;

    WavFmtChunk fmt;
    fmt.audio_format = audio_format;
    fmt.num_channels = static_cast<uint16_t>(num_channels);
    fmt.sample_rate = sample_rate;
    fmt.byte_rate = sample_rate * num_channels * bytes_per_sample;
    fmt.block_align = static_cast<uint16_t>(num_channels * bytes_per_sample);
    fmt.bits_per_sample = bits;

    WavChunkHeader data_chunk_header;
    write_tag(data_chunk_header.id, "data");
    data_chunk_header.size = data_size;

    fwrite(&header, sizeof(header), 1, f);
    fwrite(&fmt_chunk_header, sizeof(fmt_chunk_header), 1, f);
    fwrite(&fmt, sizeof(fmt), 1, f);
    fwrite(&data_chunk_header, sizeof(data_chunk_header), 1, f);

    if (as_float) {
        fwrite(buffer.data(), sizeof(float), num_samples, f);
    } else {
        // Write in chunks to avoid large temp allocations for huge files.
        constexpr size_t chunk = 4096;
        int16_t tmp[chunk];
        const float *src = buffer.data();
        size_t remaining = num_samples;
        while (remaining > 0) {
            size_t n = std::min(remaining, chunk);
            for (size_t i = 0; i < n; ++i) {
                tmp[i] = float_to_int16(src[i]);
            }
            fwrite(tmp, sizeof(int16_t), n, f);
            src += n;
            remaining -= n;
        }
    }

    fclose(f);
    return Status::ok();
}

Status wav_write(const std::string &path, const AudioBuffer &buffer) {
    return wav_write_impl(path, buffer, /*as_float=*/true);
}

Status wav_write_int16(const std::string &path, const AudioBuffer &buffer) {
    return wav_write_impl(path, buffer, /*as_float=*/false);
}

Result<std::vector<uint8_t>> wav_write_memory(const AudioBuffer &buffer) {
    if (buffer.empty()) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT, "cannot write empty audio buffer");
    }

    uint16_t bits = 32;
    uint16_t audio_format = 3; // IEEE float
    uint32_t bytes_per_sample = bits / 8;
    uint32_t num_channels = static_cast<uint32_t>(buffer.channels());
    uint32_t sample_rate = static_cast<uint32_t>(buffer.sample_rate());
    uint32_t num_samples = static_cast<uint32_t>(buffer.sample_count());
    uint32_t data_size = num_samples * bytes_per_sample;

    size_t total = sizeof(WavHeader) + sizeof(WavChunkHeader) + sizeof(WavFmtChunk)
                   + sizeof(WavChunkHeader) + data_size;
    std::vector<uint8_t> out(total);
    uint8_t *p = out.data();

    WavHeader header;
    write_tag(header.riff_tag, "RIFF");
    header.file_size = static_cast<uint32_t>(total - 8);
    write_tag(header.wave_tag, "WAVE");
    std::memcpy(p, &header, sizeof(header));
    p += sizeof(header);

    WavChunkHeader fmt_chunk_header;
    write_tag(fmt_chunk_header.id, "fmt ");
    fmt_chunk_header.size = 16;
    std::memcpy(p, &fmt_chunk_header, sizeof(fmt_chunk_header));
    p += sizeof(fmt_chunk_header);

    WavFmtChunk fmt;
    fmt.audio_format = audio_format;
    fmt.num_channels = static_cast<uint16_t>(num_channels);
    fmt.sample_rate = sample_rate;
    fmt.byte_rate = sample_rate * num_channels * bytes_per_sample;
    fmt.block_align = static_cast<uint16_t>(num_channels * bytes_per_sample);
    fmt.bits_per_sample = bits;
    std::memcpy(p, &fmt, sizeof(fmt));
    p += sizeof(fmt);

    WavChunkHeader data_chunk_header;
    write_tag(data_chunk_header.id, "data");
    data_chunk_header.size = data_size;
    std::memcpy(p, &data_chunk_header, sizeof(data_chunk_header));
    p += sizeof(data_chunk_header);

    std::memcpy(p, buffer.data(), data_size);

    return out;
}

} // namespace qwen3_speech
