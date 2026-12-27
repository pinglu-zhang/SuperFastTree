
#include "DiskMemory.h"

#include "Utils.h"
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <cerrno>
#include <limits>
#ifdef _MSC_VER
#include <io.h>
#else
#include <unistd.h>
#endif

using namespace veryfasttree;

namespace {
    // A stored string starts with a zero byte and two unaligned size_t fields.
    constexpr size_t headerSize = 1 + 2 * sizeof(size_t);

    void storeReference(std::string &s, size_t offset, size_t length) {
        s.resize(headerSize);
        s[0] = 0;
        std::memcpy(&s[1], &offset, sizeof(offset));
        std::memcpy(&s[1 + sizeof(offset)], &length, sizeof(length));
    }

    size_t storedLength(const std::string &s) {
        size_t length;
        std::memcpy(&length, s.data() + 1 + sizeof(size_t), sizeof(length));
        return length;
    }
}

DiskMemory::DiskMemory(const std::string &path, const std::string &name, size_t size) : size(size), map(0) {
    file = path + "-" + name + ".mem";
    const std::string context = file + " (" + std::to_string(size) + " bytes)";
    auto failure = [&](const char *action, int error) {
        return std::runtime_error(std::string(action) + " " + context + ": " + std::strerror(error));
    };
#ifdef _MSC_VER
    using FileSize = __int64;
#else
    using FileSize = off_t;
#endif
    if (size == 0 || size > static_cast<size_t>((std::numeric_limits<FileSize>::max)()))
        throw std::invalid_argument("Invalid mapping size for " + context);

#ifdef _MSC_VER
    int fd = _open(file.c_str(), _O_RDWR | _O_CREAT | _O_EXCL | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
    int fd = open(file.c_str(), O_RDWR | O_CREAT | O_EXCL, S_IRUSR | S_IWUSR);
#endif
    if (fd == -1)
        throw failure("Cannot create", errno);
    void *mem = MAP_FAILED;
    try {
#ifdef _MSC_VER
        const int error = _chsize_s(fd, static_cast<FileSize>(size));
        if (error) throw failure("Cannot resize", error);
#else
        if (ftruncate(fd, static_cast<FileSize>(size)) != 0)
            throw failure("Cannot resize", errno);
#endif
        mem = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (mem == MAP_FAILED)
            throw failure("Cannot map", errno);
        const int status = close(fd);
        fd = -1;
        if (status != 0)
            throw failure("Cannot close", errno);
        map = reinterpret_cast<uintptr_t>(mem);
    } catch (...) {
        if (mem != MAP_FAILED) munmap(mem, size);
        if (fd != -1) close(fd);
        std::remove(file.c_str());
        throw;
    }
}

uintptr_t DiskMemory::ptr() {
    return map;
}

size_t DiskMemory::getSize() {
    return size;
}

DiskMemory::~DiskMemory() {
    if (map != 0) {
        munmap((void *) map, size);
    }
    std::remove(file.c_str());
}

size_t DiskMemory::store(size_t offset, std::string &s) {
    if (!s.empty()) {
        size_t disp = 0;
        size_t len;
        const char *init;
        if (s[0] == 0) {
            disp = storedLength(s) - 1;
            len = s.size() - headerSize + 1;
            init = s.c_str() + headerSize;
        } else {
            len = s.size() + 1;
            init = s.c_str();
        }
        if (offset + disp + len > this->size) {
            throw std::runtime_error("input file has an invalid size for disk computing. If the file is compressed and "
                                     "is not a header file format, it must be decompressed.");
        }
        if (len > 1) {
            memcpy((void *) (map + offset + disp), init, len);
            storeReference(s, offset, disp + len);
        }
        offset += disp + len;
    }
    return offset;
}

void DiskMemory::load(std::string &s, size_t &id) {
    if (!s.empty() && s[0] == 0) {
        std::memcpy(&id, s.data() + 1, sizeof(id));
        s.resize(storedLength(s) - 1);
        std::memcpy(&s[0], (void *) (map + id), s.size());
    } else {
        id = SIZE_MAX;
    }
}

void DiskMemory::release(std::string &s, size_t &id, bool update) {
    if (id == SIZE_MAX) {
        return;
    }
    if (update) {
        std::memcpy((void *) (map + id), s.data(), s.size());
    }
    storeReference(s, id, s.size() + 1);
    s.shrink_to_fit();
}

DynDiskMemory::DynDiskMemory(const std::string &path, const std::string &name) : path(path), name(name),
                                                                                 allocated(false) {}

uintptr_t DynDiskMemory::menAllocate(void *src, size_t size) {
    allocated = true;
    if (!disk || disk->getSize() < size) {
        // Unmap and remove the old file before reopening the same path.
        disk.reset();
        disk = make_unique2<DiskMemory>(path, name, size);
    }

    if (src != nullptr) {
        memcpy((void *) (disk->ptr()), src, size);
    }
    return disk->ptr();
}

void DynDiskMemory::release() {
    allocated = false;
}

bool DynDiskMemory::inAlloc() {
    return allocated;
}

const std::string &DynDiskMemory::getName() {
    return name;
}
