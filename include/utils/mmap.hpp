#ifndef MMAP_HPP
#define MMAP_HPP

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <fstream>
#include <string>
#include <utility>

template <typename T>
class MMap {
   private:
    bool writable_ = false;

    void Create(const std::string& path, ulong size) {
        fd_ = open(path.c_str(), writable_ ? O_RDWR | O_CREAT : O_RDONLY, 0600);

        if (fd_ == -1) {
            perror("Error opening file for mmap");
            exit(1);
        }

        if (size == 0 || (writable_ && ftruncate(fd_, size) == -1)) {
            perror("Error truncating file for mmap");
            close(fd_);
            exit(1);
        }

        map_ = static_cast<T*>(mmap(nullptr, size, writable_ ? PROT_READ | PROT_WRITE : PROT_READ, MAP_SHARED, fd_, 0));
        if (map_ == MAP_FAILED) {
            perror("Error mapping file for mmap");
            close(fd_);
            exit(1);
        }
    }

   public:
    T* map_ = nullptr;
    int fd_ = -1;
    std::string path_;
    ulong size_ = 0;  // bytes
    ulong offset_ = 0;

    MMap() = default;
    ~MMap() { CloseMap(); }
    MMap(const MMap&) = delete;
    MMap& operator=(const MMap&) = delete;

    MMap(MMap&& other) noexcept { *this = std::move(other); }

    MMap& operator=(MMap&& other) noexcept {
        if (this != &other) {
            CloseMap();
            writable_ = other.writable_;
            map_ = std::exchange(other.map_, nullptr);
            fd_ = std::exchange(other.fd_, -1);
            path_ = std::move(other.path_);
            size_ = std::exchange(other.size_, 0);
            offset_ = std::exchange(other.offset_, 0);
        }
        return *this;
    }

    MMap(std::string path) : path_(path), offset_(0) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (file.fail()) {
            perror("File not exist");
            exit(1);
        }
        size_ = static_cast<ulong>(file.tellg());
        file.close();

        Create(path, size_);
    }

    MMap(std::string path, ulong size) : writable_(true), path_(path), size_(size), offset_(0) {
        // size_ must be a multiple of sizeof(T)
        if (size_ % sizeof(T) != 0)
            size_ += sizeof(T) - (size_ % sizeof(T));
        Create(path, size_);
    }

    void Write(T data) {
        if (offset_ >= 0 && offset_ < size_ / sizeof(T)) {
            map_[offset_] = data;
            offset_++;
        }
    }

    T& operator[](ulong offset) {
        if (offset >= 0 && offset < size_ / sizeof(T)) {
            return map_[offset];
        }
        static T error = 0;

        return error;
    }

    T& at(ulong offset) {
        if (offset >= 0 && offset < size_ / sizeof(T)) {
            return map_[offset];
        }
        static T error = 0;

        return error;
    }

    void CloseMap() {
        if (size_) {
            if (writable_ && msync(map_, size_, MS_SYNC) == -1) {
                perror("Error syncing memory to disk");
            }

            if (munmap(map_, size_) == -1) {
                perror("Error unmapping memory");
            }

            if (close(fd_) == -1) {
                perror("Error closing file descriptor");
            }
            size_ = 0;
            map_ = nullptr;
            fd_ = -1;
        }
    }
};

#endif