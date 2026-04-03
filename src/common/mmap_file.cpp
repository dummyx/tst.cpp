#include "mmap_file.h"
#include "logging.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef QWEN3_SPEECH_MMAP
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif
#endif // QWEN3_SPEECH_MMAP

namespace qwen3_speech {

// ---------------------------------------------------------------------------
// RAII helpers
// ---------------------------------------------------------------------------

MmapFile::MmapFile(MmapFile &&other) noexcept
    : data_(other.data_), size_(other.size_), is_mmap_(other.is_mmap_) {
    other.data_ = nullptr;
    other.size_ = 0;
    other.is_mmap_ = false;
}

MmapFile &MmapFile::operator=(MmapFile &&other) noexcept {
    if (this != &other) {
        release();
        data_ = other.data_;
        size_ = other.size_;
        is_mmap_ = other.is_mmap_;
        other.data_ = nullptr;
        other.size_ = 0;
        other.is_mmap_ = false;
    }
    return *this;
}

MmapFile::~MmapFile() {
    release();
}

void MmapFile::release() {
    if (!data_) {
        return;
    }

#ifdef QWEN3_SPEECH_MMAP
    if (is_mmap_) {
#ifdef _WIN32
        UnmapViewOfFile(data_);
#else
        munmap(data_, size_);
#endif
        data_ = nullptr;
        size_ = 0;
        return;
    }
#endif // QWEN3_SPEECH_MMAP

    // Heap-backed: free via delete[] (we allocate with new[] below).
    delete[] data_;
    data_ = nullptr;
    size_ = 0;
}

// ---------------------------------------------------------------------------
// open
// ---------------------------------------------------------------------------

Result<MmapFile> MmapFile::open(const std::string &path) {
    if (path.empty()) {
        return Status(QWEN3_SPEECH_STATUS_INVALID_ARGUMENT,
                      "mmap_file: empty path");
    }

#ifdef QWEN3_SPEECH_MMAP
    // ---- mmap path (POSIX / Win32) ----
#ifdef _WIN32
    // Windows implementation using memory-mapped files.
    HANDLE hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                               nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        return Status(QWEN3_SPEECH_STATUS_IO_ERROR,
                      "mmap_file: cannot open file: " + path);
    }

    LARGE_INTEGER file_size;
    if (!GetFileSizeEx(hFile, &file_size) || file_size.QuadPart <= 0) {
        CloseHandle(hFile);
        return Status(QWEN3_SPEECH_STATUS_IO_ERROR,
                      "mmap_file: cannot determine file size: " + path);
    }

    HANDLE hMapping = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMapping) {
        CloseHandle(hFile);
        return Status(QWEN3_SPEECH_STATUS_IO_ERROR,
                      "mmap_file: CreateFileMapping failed: " + path);
    }

    void *addr = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(hMapping);
    CloseHandle(hFile);

    if (!addr) {
        return Status(QWEN3_SPEECH_STATUS_IO_ERROR,
                      "mmap_file: MapViewOfFile failed: " + path);
    }

    MmapFile mf;
    mf.data_ = static_cast<uint8_t *>(addr);
    mf.size_ = static_cast<size_t>(file_size.QuadPart);
    mf.is_mmap_ = true;
    return mf;

#else // POSIX
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return Status(QWEN3_SPEECH_STATUS_IO_ERROR,
                      "mmap_file: cannot open file: " + path);
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return Status(QWEN3_SPEECH_STATUS_IO_ERROR,
                      "mmap_file: cannot stat file: " + path);
    }

    void *addr = mmap(nullptr, static_cast<size_t>(st.st_size),
                      PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);

    if (addr == MAP_FAILED) {
        return Status(QWEN3_SPEECH_STATUS_IO_ERROR,
                      "mmap_file: mmap failed: " + path);
    }

    MmapFile mf;
    mf.data_ = static_cast<uint8_t *>(addr);
    mf.size_ = static_cast<size_t>(st.st_size);
    mf.is_mmap_ = true;
    return mf;
#endif // _WIN32 / POSIX

#else // !QWEN3_SPEECH_MMAP
    // ---- Fallback: read entire file into heap ----
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) {
        return Status(QWEN3_SPEECH_STATUS_IO_ERROR,
                      "mmap_file: cannot open file: " + path);
    }

    fseek(f, 0, SEEK_END);
    long file_size = ftell(f);
    fseek(f, 0, SEEK_SET);

    if (file_size <= 0) {
        fclose(f);
        return Status(QWEN3_SPEECH_STATUS_IO_ERROR,
                      "mmap_file: empty or unreadable file: " + path);
    }

    auto *buf = new uint8_t[static_cast<size_t>(file_size)];
    size_t read_count = fread(buf, 1, static_cast<size_t>(file_size), f);
    fclose(f);

    if (read_count != static_cast<size_t>(file_size)) {
        delete[] buf;
        return Status(QWEN3_SPEECH_STATUS_IO_ERROR,
                      "mmap_file: failed to read entire file: " + path);
    }

    MmapFile mf;
    mf.data_ = buf;
    mf.size_ = static_cast<size_t>(file_size);
    mf.is_mmap_ = false;
    return mf;
#endif // QWEN3_SPEECH_MMAP
}

} // namespace qwen3_speech
