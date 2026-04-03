#ifndef QWEN3_SPEECH_COMMON_MMAP_FILE_H
#define QWEN3_SPEECH_COMMON_MMAP_FILE_H

#include "qwen3_speech/status.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace qwen3_speech {

// RAII memory-mapped file wrapper.
// Uses mmap on POSIX when QWEN3_SPEECH_MMAP is defined, otherwise falls back to fread.
class MmapFile {
public:
    MmapFile() = default;
    ~MmapFile();

    MmapFile(MmapFile &&other) noexcept;
    MmapFile &operator=(MmapFile &&other) noexcept;

    MmapFile(const MmapFile &) = delete;
    MmapFile &operator=(const MmapFile &) = delete;

    // Open and map the file at the given path.
    static Result<MmapFile> open(const std::string &path);

    const uint8_t *data() const { return data_; }
    size_t size() const { return size_; }
    bool is_mapped() const { return data_ != nullptr; }

    // Whether the file is backed by mmap (true) or heap allocation (false).
    bool is_mmap() const { return is_mmap_; }

private:
    void release();

    uint8_t *data_ = nullptr;
    size_t size_ = 0;
    bool is_mmap_ = false;
};

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_COMMON_MMAP_FILE_H
