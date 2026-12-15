
#include "DiskMemory.h"

#include "Utils.h"
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <cerrno>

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
    int fd = open(file.c_str(), O_RDWR | O_CREAT, S_IRUSR | S_IWUSR);
    if (fd == -1) {
        throw std::runtime_error("disk memory path is invalid: " + file);
    }
    lseek(fd, size, SEEK_SET);
    if (write(fd, "", 1) == -1) {
        throw std::runtime_error("disk memory truncation error: " + std::string(std::strerror(errno)));
    }
    void *mem = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mem == MAP_FAILED) {
        throw std::runtime_error("memory mapping fails: " + std::string(std::strerror(errno)));
    }
    close(fd);
    map = (uintptr_t) mem;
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
    remove(file.c_str());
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
            throw std::runtime_error("input file has a invalid size for disk computing. If the file is compressed and "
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
